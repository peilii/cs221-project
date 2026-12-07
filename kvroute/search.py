"""Throughput-optimizing routing: supervised warm start, then cross-entropy-method policy search.

The TTFT model (kvroute.mlp) is greedy: it picks the worker that gives *this* request the
lowest TTFT. Throughput also depends on what a decision does to later requests (which prefixes
stay cached where, how much the same prefix is duplicated across workers). Policy search
optimizes the long-run objective directly: each candidate policy replays the training trace in
closed loop and is scored by steady-state tokens/s. Exploration happens only in simulation.

A training condition is (trace, in-flight count, prefill workers, decode workers). Training on
several topologies at once (domain randomization) asks for one policy that works across cluster
shapes; held-out topologies test whether it does.

    python -m kvroute.search --trace synthetic_trace.jsonl --out results/throughput_synthetic \
        --train-topologies 20x10 --train-concurrency 128 256 512 768
    python -m kvroute.search --trace synthetic_trace.jsonl --out results/topology_general \
        --train-topologies 10x5 20x10 20x20 30x10 --test-topologies 8x4 10x10 16x8 24x6 12x12 \
        --load-per-prefill 6.4 12.8 25.6 38.4
"""

from __future__ import annotations

import argparse
import copy
import itertools
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from kvroute import mlp, sim

# (trace path, in-flight count, prefill workers, decode workers)
Condition = tuple[str, int, int, int, int | None]  # ... prefill, decode, KV tokens per worker


def tlabel(topo: tuple) -> str:
    """(prefill, decode, kv tokens) -> "20P/10D" or "20P/10D, 16M KV"."""
    label = f"{topo[0]}P/{topo[1]}D"
    label += f", {topo[2] / 1e6:g}M KV" if len(topo) > 2 and topo[2] else ""
    return label + (", AgentX" if len(topo) > 3 and topo[3] else "")


def ckey(cond) -> tuple:
    """Table key of a condition: topology, KV size, and whether it is an AgentX condition."""
    return (*cond[2:5], cond[0] in WEKA_TRACES)


# AgentX profile used for Weka traces in mixed-workload runs (calibrated against live AIPerf).
AGENTX_PROFILE = {"duration_seconds": 600, "tree_idle_cap_seconds": 300, "global_idle_cap_seconds": 10}


def _run_kwargs(opts: dict, load: int, prefill: int, decode: int, kv: int | None = None,
                trace: str | None = None) -> dict:
    """Mooncake traces load the cluster by in-flight requests; agentic (Weka) traces by lanes of
    concurrent sessions. A run is agentic when the whole search is (`trace_format`) or when this
    condition's trace is one of `weka_traces` (mixed-workload search)."""
    mixed = trace is not None and trace in opts.get("weka_traces", ())
    agentic = mixed or opts.get("trace_format", "mooncake") != "mooncake"
    return dict(
        topology=sim.Topology(prefill, decode, kv if kv is not None else opts.get("kv_tokens")),
        concurrency=None if agentic else load,
        lanes=load if agentic else None,
        trace_format="weka" if agentic else "mooncake",
        agentic_profile=(opts.get("agentic_profile") or AGENTX_PROFILE) if agentic else None,
        agentic_warmup=True if mixed else opts.get("agentic_warmup", False),
    )


def _score(job: dict) -> dict:
    m = sim.run(
        job["trace"],
        job["policy"],
        workdir=job["workdir"],
        **_run_kwargs(job.get("opts", {}), job["concurrency"], job["prefill"], job["decode"], job.get("kv"), job["trace"]),
    )["metrics"]
    return {k: m[k] for k in ("steady_tok_s", "p50_ttft_ms", "mean_ttft_ms", "p90_ttft_ms", "p99_ttft_ms", "prefix_reuse",
                              "max_worker_share", "worker_share_cv")}


class Evaluator:
    """Replays policies on fixed conditions in a process pool."""

    def __init__(self, jobs: int, out: Path, opts: dict | None = None):
        self.workdir = str(out / "work")
        self.opts = opts or {}
        self.pool = ProcessPoolExecutor(jobs, mp_context=mp.get_context("spawn"))

    def run(self, policies: list[sim.Policy], conditions: list[Condition]) -> list[list[dict]]:
        jobs = [
            dict(trace=t, concurrency=c, policy=p, prefill=pw, decode=dw, kv=kv, workdir=self.workdir, opts=self.opts)
            for p in policies
            for t, c, pw, dw, kv in conditions
        ]
        flat = list(self.pool.map(_score, jobs))
        n = len(conditions)
        return [flat[i * n : (i + 1) * n] for i in range(len(policies))]


# Weight of the TTFT term in the objective; 0 optimizes throughput alone.
TTFT_WEIGHT = 0.0
# TTFT percentiles whose regressions (vs the reference policy) the objective charges.
TTFT_METRICS = ("p90_ttft_ms",)
# Workload group of each training condition (its trace); when set, the objective averages within
# each workload first, so a few slow AgentX conditions weigh as much as many synthetic ones.
GROUPS: list | None = None
# Weka (AgentX) traces in a mixed-workload search, for labels.
WEKA_TRACES: set = set()


def relative_throughput(rows: list[dict], base: list[dict]) -> float:
    """Training objective, averaged over conditions, relative to the reference policy.

    Throughput term: steady tok/s / reference. With TTFT_WEIGHT > 0, subtract
    TTFT_WEIGHT x (p90 TTFT / reference - 1) when p90 TTFT is worse than the reference, so a
    policy cannot buy throughput with a latency regression at light load. Normalizing per
    condition keeps large topologies from dominating."""
    scores = []
    for r, b in zip(rows, base):
        score = r["steady_tok_s"] / b["steady_tok_s"]
        if TTFT_WEIGHT > 0:
            for key in TTFT_METRICS:
                score -= TTFT_WEIGHT * max(0.0, r[key] / b[key] - 1.0)
        scores.append(score)
    if GROUPS is not None and len(GROUPS) == len(scores):
        by_group: dict = {}
        for g, sc in zip(GROUPS, scores):
            by_group.setdefault(g, []).append(sc)
        return float(np.mean([np.mean(v) for v in by_group.values()]))
    return float(np.mean(scores))


def flatten(params: dict, scope: str) -> np.ndarray:
    layers = params["layers"] if scope == "all" else params["layers"][-1:]
    return np.concatenate([np.ravel(l["weight"]) for l in layers] + [np.ravel(l["bias"]) for l in layers])


def unflatten(params: dict, flat: np.ndarray, scope: str) -> dict:
    """Write searched values back; scope "last" searches only the output layer."""
    p = copy.deepcopy(params)
    layers = p["layers"] if scope == "all" else p["layers"][-1:]
    i = 0
    for l in layers:
        shape = np.shape(l["weight"])
        n = int(np.prod(shape))
        l["weight"] = np.reshape(flat[i : i + n], shape).tolist()
        i += n
    for l in layers:
        n = len(l["bias"])
        l["bias"] = list(map(float, flat[i : i + n]))
        i += n
    return p


def parse_topology(text: str) -> tuple[int, int]:
    p, d = text.lower().split("x")
    return int(p), int(d)


def make_conditions(trace: Path, topologies, concurrencies, load_per_prefill, max_concurrency) -> list[Condition]:
    """Explicit in-flight counts, or counts scaled by prefill workers so that every topology is
    tested at the same per-worker pressure. Topologies are (prefill, decode, kv tokens)."""
    conds = []
    for p, d, kv in topologies:
        counts = [int(round(k * p)) for k in load_per_prefill] if load_per_prefill else concurrencies
        conds += [(str(trace), c, p, d, kv) for c in counts if c <= max_concurrency]
    return conds


def pad_model(params: dict) -> dict:
    """Widen a model trained on fewer features: new inputs get zero weight (mean 0, std 1), so
    the padded model routes exactly like the original until search moves those weights."""
    from kvroute import NUM_FEATURES

    p = json.loads(json.dumps(params))
    extra = NUM_FEATURES - len(p["feature_mean"])
    if extra > 0:
        p["feature_mean"] += [0.0] * extra
        p["feature_std"] += [1.0] * extra
        p["layers"][0]["weight"] = [row + [0.0] * extra for row in p["layers"][0]["weight"]]
    return p


def warm_start(args, conditions: list[Condition], out: Path, opts: dict) -> dict:
    """Fit the TTFT model on decisions logged in closed loop around the additive heuristic,
    at the middle load of each training topology."""
    by_topo: dict[tuple, list[Condition]] = {}
    for cond in conditions:
        by_topo.setdefault(cond[2:], []).append(cond)
    xs, ys = [], []
    for i, conds in enumerate(by_topo.values()):
        trace, c, p, d, kv = sorted(conds, key=lambda x: x[1])[len(conds) // 2]
        res = sim.run_logged(
            trace,
            {**sim.heuristic_params(), "epsilon": args.epsilon, "seed": args.seed + i},
            out / f"decisions_{p}x{d}_c{c}.jsonl",
            name=f"collect_{p}x{d}_c{c}",
            workdir=out / "work",
            **_run_kwargs(opts, c, p, d, kv),
        )
        x, y, stats = sim.join_log(res)
        print(json.dumps({"collect": f"{p}x{d} c={c}", **stats}), flush=True)
        xs.append(np.array(x))
        ys.append(np.log(np.array(y)))
    params, history = mlp.fit(
        np.concatenate(xs), np.concatenate(ys), hidden=tuple(args.hidden), epochs=args.epochs, seed=args.seed
    )
    print(json.dumps({"warm_start_val_r2": history["val_r2"]}), flush=True)
    return params


def cem(args, ev: Evaluator, init: dict, conditions, base_rows, log: list) -> tuple[dict, float]:
    """Cross-entropy method over the selected weights; keeps the best policy seen."""
    rng = np.random.default_rng(args.seed)
    mean = flatten(init, args.scope)
    std = np.abs(mean) * args.sigma + args.sigma * np.mean(np.abs(mean))
    best = (init, relative_throughput(ev.run([sim.learned("init", init)], conditions)[0], base_rows))
    log.append({"iter": 0, "best": best[1], "mean_candidate": best[1]})
    print(json.dumps(log[-1]), flush=True)
    n_elite = max(2, int(args.pop * args.elite_frac))
    for it in range(1, args.iters + 1):
        thetas = [mean] + [mean + std * rng.standard_normal(mean.shape) for _ in range(args.pop - 1)]
        cands = [unflatten(init, th, args.scope) for th in thetas]
        rows = ev.run([sim.learned(f"cem{it}_{i}", p) for i, p in enumerate(cands)], conditions)
        scores = np.array([relative_throughput(r, base_rows) for r in rows])
        order = np.argsort(-scores)
        if scores[order[0]] > best[1]:
            best = (cands[order[0]], float(scores[order[0]]))
        elite = np.array([thetas[i] for i in order[:n_elite]])
        mean = elite.mean(axis=0)
        std = elite.std(axis=0) + 1e-3 * np.mean(np.abs(mean))
        log.append({"iter": it, "best": best[1], "mean_candidate": float(scores.mean()),
                    "elite_mean": float(scores[order[:n_elite]].mean())})
        print(json.dumps(log[-1]), flush=True)
    return best


def tuned_default(args, ev: Evaluator, conditions, base_rows) -> tuple[sim.Policy, float, list]:
    """Grid-search Dynamo's default cost function on the same training objective."""
    grid = list(itertools.product(args.grid_credit, args.grid_load_scale))
    pols = [
        sim.Policy(
            f"default_c{c:g}_l{l:g}",
            selection={"type": "dynamo-default-cost-fn",
                       "parameters": {"overlap_score_credit": c, "prefill_load_scale": l}},
        )
        for c, l in grid
    ]
    rows = ev.run(pols, conditions)
    scores = [relative_throughput(r, base_rows) for r in rows]
    table = [{"overlap_score_credit": c, "prefill_load_scale": l, "train_rel_tput": s}
             for (c, l), s in zip(grid, scores)]
    i = int(np.argmax(scores))
    return pols[i], scores[i], table


def render(args, results: dict, conditions: list[Condition], train_topos, header: list[str]) -> list[str]:
    """Per-topology tables plus a cross-topology summary, all relative to kv_default."""
    names = list(results)
    base = results["kv_default"]
    baseline_names = [n for n in names if n in ("kv_default", "two_tier", "tuned_default", "least_loaded", "round_robin")]
    learned_names = [n for n in names if n not in baseline_names]
    topos = list(dict.fromkeys(ckey(cond) for cond in conditions))
    md = list(header)

    md += ["## Summary: mean steady tok/s change vs kv_default per topology\n",
           "| topology | seen in training | " + " | ".join(names) + " | best learned vs best baseline |",
           "|" + "---|" * (len(names) + 3)]
    for topo in topos:
        idx = [i for i, cond in enumerate(conditions) if ckey(cond) == topo]
        rel = {n: np.mean([results[n][i]["steady_tok_s"] / base[i]["steady_tok_s"] - 1 for i in idx]) for n in names}
        # Per condition: best learned policy vs best baseline at that condition, then averaged.
        gaps = [max(results[n][i]["steady_tok_s"] for n in learned_names)
                / max(results[n][i]["steady_tok_s"] for n in baseline_names) - 1 for i in idx] if learned_names else [np.nan]
        seen = "yes" if topo in train_topos else "no"
        md.append(f"| {tlabel(topo)} | {seen} | " + " | ".join(f"{rel[n] * 100:+.1f}%" for n in names)
                  + f" | {np.mean(gaps) * 100:+.1f}% |")

    for metric, label in (("p50_ttft_ms", "p50 TTFT"), ("mean_ttft_ms", "mean TTFT"), ("p90_ttft_ms", "p90 TTFT"),
                          ("p99_ttft_ms", "p99 TTFT")):
        md += [f"\n## Summary: mean {label} change vs kv_default per topology (negative is better)\n",
               "| topology | " + " | ".join(names) + " |", "|" + "---|" * (len(names) + 1)]
        for topo in topos:
            idx = [i for i, cond in enumerate(conditions) if ckey(cond) == topo]
            md.append(f"| {tlabel(topo)} | " + " | ".join(
                f"{np.mean([results[n][i][metric] / base[i][metric] - 1 for i in idx]) * 100:+.1f}%" for n in names) + " |")
    md += ["\n## Summary: mean prefix reuse and worker-share CV per topology\n",
           "| topology | " + " | ".join(names) + " |", "|" + "---|" * (len(names) + 1)]
    for topo in topos:
        idx = [i for i, cond in enumerate(conditions) if ckey(cond) == topo]
        md.append(f"| {tlabel(topo)} | " + " | ".join(
            f"{np.mean([results[n][i]['prefix_reuse'] for i in idx]):.2f} / {np.mean([results[n][i]['worker_share_cv'] for i in idx]):.2f}"
            for n in names) + " |")

    for topo in topos:
        idx = [i for i, cond in enumerate(conditions) if ckey(cond) == topo]
        cs = [conditions[i][1] for i in idx]
        md += [f"\n## {tlabel(topo)}: steady k tok/s (change vs kv_default)\n",
               "| policy | " + " | ".join(f"c={c}" for c in cs) + " |", "|" + "---|" * (len(cs) + 1)]
        for n in names:
            cells = [f"{results[n][i]['steady_tok_s'] / 1e3:.0f} "
                     f"({(results[n][i]['steady_tok_s'] / base[i]['steady_tok_s'] - 1) * 100:+.1f}%)" for i in idx]
            md.append(f"| {n} | " + " | ".join(cells) + " |")
    return md


def main() -> None:
    ap = argparse.ArgumentParser(prog="kvroute.search")
    ap.add_argument("--trace", required=True, help="Mooncake trace to split, or Weka training sessions")
    ap.add_argument("--test-trace", default=None, help="Weka held-out sessions (Weka traces are not sliced)")
    ap.add_argument("--trace-format", choices=["mooncake", "weka"], default="mooncake")
    ap.add_argument("--kv-tokens", type=int, nargs="*", default=[],
                    help="KV cache tokens per worker; several values cross with the topologies (default: mocker's 1M)")
    ap.add_argument("--profile-duration", type=float, default=600.0, help="Weka: AgentX profile run seconds")
    ap.add_argument("--init-model", default=None, help="start CEM from this model instead of a warm start")
    ap.add_argument("--agentx-train", default=None, help="Weka sessions to add as AgentX training conditions")
    ap.add_argument("--agentx-test", default=None, help="Weka sessions for AgentX evaluation conditions")
    ap.add_argument("--agentx-lanes", type=int, nargs="+", default=[256, 512, 1024])
    ap.add_argument("--agentx-kv", type=int, default=16_000_000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--train-topologies", nargs="+", default=["20x10"], help="PxD, e.g. 20x10")
    ap.add_argument("--test-topologies", nargs="*", default=[], help="extra held-out topologies")
    ap.add_argument("--train-start", type=int, default=0)
    ap.add_argument("--train-n", type=int, default=2000)
    ap.add_argument("--test-start", type=int, default=2000)
    ap.add_argument("--test-n", type=int, default=1993)
    ap.add_argument("--train-concurrency", type=int, nargs="+", default=[128, 256, 512, 768])
    ap.add_argument("--test-concurrency", type=int, nargs="+", default=[128, 256, 384, 512, 768])
    ap.add_argument("--load-per-prefill", type=float, nargs="*", default=[],
                    help="in-flight requests per prefill worker; overrides the explicit counts")
    ap.add_argument("--max-concurrency", type=int, default=768,
                    help="cap so the 2,000-request windows still have a steady-state phase")
    ap.add_argument("--extra-model", nargs="*", default=[], help="name=path of frozen models to evaluate")
    ap.add_argument("--epsilon", type=float, default=0.3)
    ap.add_argument("--hidden", type=int, nargs="*", default=[8])
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--pop", type=int, default=48)
    ap.add_argument("--elite-frac", type=float, default=0.2)
    ap.add_argument("--sigma", type=float, default=0.3)
    ap.add_argument("--scope", choices=["last", "all"], default="all", help="which weights CEM searches")
    ap.add_argument("--grid-credit", type=float, nargs="*", default=[0.5, 1.0, 2.0, 4.0])
    ap.add_argument("--grid-load-scale", type=float, nargs="*", default=[0.25, 0.5, 1.0, 2.0, 4.0])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ttft-metrics", nargs="+", default=["p90"], choices=["p50", "mean", "p90", "p99"],
                    help="TTFT statistics whose regressions the objective charges")
    ap.add_argument("--ttft-weight", type=float, default=0.0,
                    help="penalty per unit of p90 TTFT regression vs kv_default (0: throughput only)")
    ap.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args()

    global TTFT_WEIGHT, TTFT_METRICS
    TTFT_WEIGHT = args.ttft_weight
    TTFT_METRICS = tuple(f"{m}_ttft_ms" for m in args.ttft_metrics)
    t0 = time.time()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.trace_format == "weka":
        train, test = Path(args.trace), Path(args.test_trace)
        opts = {"trace_format": "weka", "agentic_warmup": True,
                "agentic_profile": {"duration_seconds": args.profile_duration,
                                    "tree_idle_cap_seconds": 300, "global_idle_cap_seconds": 10}}
    else:
        train = sim.slice_trace(args.trace, out / "train_trace.jsonl", args.train_start, args.train_n)
        test = sim.slice_trace(args.trace, out / "test_trace.jsonl", args.test_start, args.test_n)
        opts = {}
    kvs = args.kv_tokens or [None]
    train_topos = [(*parse_topology(t), kv) for t in args.train_topologies for kv in kvs]
    test_topos = train_topos + [(*parse_topology(t), kv) for t in args.test_topologies for kv in kvs
                                if (*parse_topology(t), kv) not in train_topos]
    train_cond = make_conditions(train, train_topos, args.train_concurrency, args.load_per_prefill, args.max_concurrency)
    global GROUPS, WEKA_TRACES
    if args.agentx_train:
        WEKA_TRACES = {str(Path(args.agentx_train)), str(Path(args.agentx_test or args.agentx_train))}
        opts["weka_traces"] = WEKA_TRACES
        train_cond += [(str(Path(args.agentx_train)), l, 20, 10, args.agentx_kv) for l in args.agentx_lanes]
        GROUPS = [c[0] for c in train_cond]
    test_cond = make_conditions(test, test_topos, args.test_concurrency, args.load_per_prefill, args.max_concurrency)
    if args.agentx_test:
        test_cond += [(str(Path(args.agentx_test)), l, 20, 10, args.agentx_kv) for l in args.agentx_lanes]
    ev = Evaluator(args.jobs, out, opts)

    if args.init_model:
        supervised = pad_model(json.loads(Path(args.init_model).read_text()))
    else:
        supervised = warm_start(args, train_cond, out, opts)
    base_train = ev.run([sim.BASELINES["kv_default"]], train_cond)[0]
    log: list = []
    best, best_train = cem(args, ev, supervised, train_cond, base_train, log)
    tuned, tuned_train, grid = tuned_default(args, ev, train_cond, base_train)
    two_tier_train = relative_throughput(ev.run([sim.BASELINES["two_tier"]], train_cond)[0], base_train)
    (out / "supervised_model.json").write_text(json.dumps(supervised))
    (out / "cem_model.json").write_text(json.dumps(best))
    (out / "search_log.json").write_text(json.dumps({"cem": log, "tuned_default_grid": grid}, indent=1))

    # Held-out evaluation: the later half of the trace, on training and held-out topologies.
    policies = [sim.BASELINES[n] for n in ("kv_default", "two_tier")]
    policies += [sim.Policy("tuned_default", selection=tuned.selection),
                 sim.learned("init_model" if args.init_model else "supervised_ttft", supervised)]
    for spec in args.extra_model:
        name, path = spec.split("=", 1)
        policies.append(sim.learned(name, json.loads(Path(path).read_text())))
    policies.append(sim.learned("cem_throughput", best))
    rows = ev.run(policies, test_cond)
    results = {p.name: r for p, r in zip(policies, rows)}
    (out / "test_results.json").write_text(json.dumps(
        {"conditions": test_cond, "results": results}, indent=1))

    load = (f"{args.load_per_prefill} in flight per prefill worker (capped at {args.max_concurrency})"
            if args.load_per_prefill else f"in-flight counts {args.test_concurrency}")
    header = [f"# Throughput search: {Path(args.trace).name}\n",
              f"Deterministic closed-loop replay, steady-state tokens/s. Train requests "
              f"{args.train_start}–{args.train_start + args.train_n} on {args.train_topologies}; test requests "
              f"{args.test_start}–{args.test_start + args.test_n} on {[tlabel(t) for t in test_topos]}; {load}.\n",
              f"Training objective (steady tok/s relative to kv_default, mean over {len(train_cond)} conditions): "
              f"CEM {best_train:.3f}, tuned Dynamo default {tuned_train:.3f} (`{tuned.name}`), two_tier "
              f"{two_tier_train:.3f}. CEM searched {args.scope} weights of an MLP with hidden {args.hidden}; "
              f"{args.iters} iterations x {args.pop} candidates, seed {args.seed}.\n"]
    md = render(args, results, test_cond, train_topos, header)
    md += ["\n## CEM progress (training objective)\n", "| iter | best | elite mean | candidate mean |",
           "|---|---|---|---|"]
    md += [f"| {l['iter']} | {l['best']:.3f} | {l.get('elite_mean', l['best']):.3f} | {l['mean_candidate']:.3f} |" for l in log]
    md.append(f"\nWall time {time.time() - t0:.0f} s.")
    (out / "THROUGHPUT.md").write_text("\n".join(md))
    print("\n".join(md))
    ev.pool.shutdown()


if __name__ == "__main__":
    main()
