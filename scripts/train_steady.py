"""Train a prefill routing policy for AgentX at 256 sessions on steady-state TTFT.

Earlier policies were trained on throughput over the whole run; in the simulator most of the
routing gain sits in a start-up congestion episode (120-300 s, see warmup_split.py) that the live
measurement does not contain. This search scores only requests that arrive 300 s or later, which is
where simulator and live agree (router-queue settings: 1-4% in both).

Policy: a linear cost over the 13 router features (the cs221-learned-cost plugin with one layer),
started from Dynamo's default cost (uncached tokens + queued prefill tokens, 1:1). Search: the
cross-entropy method on the training sessions, two snapshot seeds per candidate, scored against
Dynamo's built-in KV router on the same seeds. Then the best policy is evaluated on the held-out
test sessions and written as a router-policy YAML for the live frontend.

    python scripts/train_steady.py OUT_DIR [--iters 15] [--pop 24] [--train-seeds 0,1] [--test-seeds 0,1,2,3]
"""

import argparse
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml

from kvroute import FEATURE_NAMES, search, sim

DATA = Path(__file__).resolve().parents[1].parent / "data" / "agentx_weka"
TRAIN, TEST = DATA / "train_sessions.jsonl", DATA / "test_sessions.jsonl"
PROFILE = {"duration_seconds": 600, "tree_idle_cap_seconds": 300, "global_idle_cap_seconds": 10}
STEADY_FROM_S = 300
LANES, PREFILL, DECODE, KV, LAG_MS = 256, 20, 10, 16_000_000, 50.0
THROUGHPUT_PENALTY = 2.0  # per unit of relative throughput lost


def evaluate(job):
    """Steady-state metrics of one policy on one trace and seed."""
    trace, policy, seed = job
    out = sim.run(str(trace), policy, topology=sim.Topology(PREFILL, DECODE, KV), lanes=LANES, trace_format="weka",
                  agentic_profile=PROFILE, agentic_warmup=True, kv_event_lag_ms=LAG_MS, snapshot_seed=seed,
                  workdir="/tmp/kvroute_train_steady")
    reqs = out["requests"]
    t0 = min(r["arrival_ms"] for r in reqs)
    steady = [r for r in reqs if r["arrival_ms"] - t0 >= STEADY_FROM_S * 1e3]
    t = np.array([r["ttft_ms"] if r["ttft_ms"] is not None else np.nan for r in steady], dtype=float)
    t = t[~np.isnan(t)]  # requests still in flight when the replay stops
    m = out["metrics"]
    if len(t) == 0:  # a candidate so bad that no steady-state request got a first token
        return {"mean": np.inf, "p50": np.inf, "p90": np.inf, "p99": np.inf, "req_s": m["req_s"] or 0.0,
                "all_mean": np.inf, "all_p90": np.inf, "reuse": m["prefix_reuse"], "share_cv": m["worker_share_cv"]}
    return {"mean": float(t.mean()), "p50": float(np.percentile(t, 50)), "p90": float(np.percentile(t, 90)),
            "p99": float(np.percentile(t, 99)), "req_s": m["req_s"], "all_mean": m["mean_ttft_ms"],
            "all_p90": m["p90_ttft_ms"], "reuse": m["prefix_reuse"], "share_cv": m["worker_share_cv"]}


def score(rows, base):
    """Mean over seeds of -(relative mean TTFT + relative p90 TTFT) / 2, minus a throughput-loss penalty."""
    s = []
    for r, b in zip(rows, base):
        if not np.isfinite(r["mean"]):
            s.append(-10.0)
            continue
        ttft = 0.5 * (r["mean"] / b["mean"] - 1) + 0.5 * (r["p90"] / b["p90"] - 1)
        s.append(-ttft - THROUGHPUT_PENALTY * max(0.0, 1 - r["req_s"] / b["req_s"]))
    return float(np.mean(s))


def run_all(pool, policies, trace, seeds):
    jobs = [(trace, p, s) for p in policies for s in seeds]
    flat = list(pool.map(evaluate, jobs))
    return [flat[i * len(seeds):(i + 1) * len(seeds)] for i in range(len(policies))]


def default_equivalent() -> dict:
    """Dynamo's default prefill cost in the plugin's units: queued prefill tokens + uncached tokens
    + the load input's projected KV footprint, 1:1:1 (overlap_score_credit 1, prefill_load_scale 1,
    decode_active_request_weight 0)."""
    p = search.pad_model(sim.heuristic_params())
    p["layers"][0]["weight"][0][FEATURE_NAMES.index("decode_cost_k")] = 1.0
    return p


def describe(params):
    w = params["layers"][0]["weight"][0]
    scale = w[FEATURE_NAMES.index("uncached_k")] or 1.0
    return {n: round(v / scale, 3) for n, v in zip(FEATURE_NAMES, w) if abs(v / scale) >= 0.01}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--iters", type=int, default=15)
    ap.add_argument("--pop", type=int, default=24)
    ap.add_argument("--elite-frac", type=float, default=0.25)
    ap.add_argument("--sigma", type=float, default=0.5)
    ap.add_argument("--train-seeds", default="0,1")
    ap.add_argument("--test-seeds", default="0,1,2,3")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    train_seeds = [int(s) for s in a.train_seeds.split(",")]
    test_seeds = [int(s) for s in a.test_seeds.split(",")]
    log = open(out / "progress.jsonl", "a")

    def emit(d):
        print(json.dumps(d), flush=True)
        log.write(json.dumps(d) + "\n")
        log.flush()

    init = default_equivalent()
    rng = np.random.default_rng(a.seed)
    with ProcessPoolExecutor(a.jobs, mp_context=mp.get_context("spawn")) as pool:
        base = run_all(pool, [sim.BASELINES["kv_default"]], TRAIN, train_seeds)[0]
        emit({"kv_default_train": base})
        mean = search.flatten(init, "all")
        std = np.full_like(mean, a.sigma)  # absolute: features are in thousands of tokens or ratios
        no_decode = search.pad_model(sim.heuristic_params())
        init_rows, nd_rows = run_all(pool, [sim.learned("init", init), sim.learned("no_decode", no_decode)],
                                     TRAIN, train_seeds)
        init_score = score(init_rows, base)
        best = (init, init_score)
        emit({"iter": 0, "best": best[1], "init_vs_kv_default": init_score,
              "without_decode_cost_vs_kv_default": score(nd_rows, base), "init_rows": init_rows})
        n_elite = max(2, int(a.pop * a.elite_frac))
        for it in range(1, a.iters + 1):
            thetas = [mean] + [mean + std * rng.standard_normal(mean.shape) for _ in range(a.pop - 1)]
            cands = [search.unflatten(init, th, "all") for th in thetas]
            rows = run_all(pool, [sim.learned(f"s{it}_{i}", p) for i, p in enumerate(cands)], TRAIN, train_seeds)
            scores = np.array([score(r, base) for r in rows])
            order = np.argsort(-scores)
            if scores[order[0]] > best[1]:
                best = (cands[order[0]], float(scores[order[0]]))
            elite = np.array([thetas[i] for i in order[:n_elite]])
            mean, std = elite.mean(axis=0), elite.std(axis=0) + 0.02
            emit({"iter": it, "best": best[1], "elite_mean": float(scores[order[:n_elite]].mean()),
                  "candidate_mean": float(scores.mean()), "best_weights": describe(best[0])})
        (out / "best_model.json").write_text(json.dumps(best[0], indent=1))

        # Held-out sessions, more seeds: best policy and the mean of the final distribution vs Dynamo default.
        final_mean = search.unflatten(init, mean, "all")
        pols = [sim.BASELINES["kv_default"], sim.learned("trained_best", best[0]), sim.learned("trained_mean", final_mean)]
        res = run_all(pool, pols, TEST, test_seeds)
    keys = ["req_s", "mean", "p50", "p90", "p99", "all_mean", "all_p90"]
    lines = [f"# Steady-state-trained policy, AgentX test sessions, {LANES} sessions, {PREFILL}P/{DECODE}D, "
             f"seeds {test_seeds}",
             "", f"Steady state = arrivals at {STEADY_FROM_S} s or later. Change vs Dynamo's KV router per seed, "
             "averaged (min..max). `all_*` = every request, including the start-up congestion.", "",
             "| policy | " + " | ".join(keys) + " | reuse | share CV |", "|---" * (len(keys) + 3) + "|"]
    for pol, rows in zip(pols, res):
        cells = []
        for k in keys:
            d = [(r[k] / b[k] - 1) * 100 for r, b in zip(rows, res[0])]
            cells.append(f"{np.mean(d):+.1f}% ({min(d):+.1f}..{max(d):+.1f})")
        lines.append(f"| {pol.name} | " + " | ".join(cells) +
                     f" | {np.mean([r['reuse'] for r in rows]):.3f} | {np.mean([r['share_cv'] for r in rows]):.2f} |")
    b = {k: np.mean([r[k] for r in res[0]]) for k in keys}
    lines += ["", "kv_default absolute (mean over seeds): " + ", ".join(f"{k} {v:.2f}" for k, v in b.items()),
              "", f"Best weights (relative to uncached_k): {describe(best[0])}"]
    (out / "RESULT.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    policy_yaml = {"worker_selection": {"prefill": {"type": "cs221-learned-cost", "parameters": best[0]}}}
    (out / "policy.yaml").write_text("# Linear cost trained on steady-state TTFT, AgentX 256 sessions\n"
                                     + yaml.safe_dump(policy_yaml))
    emit({"done": True})


if __name__ == "__main__":
    main()
