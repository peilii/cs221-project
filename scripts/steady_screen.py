"""Screen routing settings for AgentX at 256 sessions on steady-state metrics, with a TTFT breakdown.

Runs on the sessions the live harness replays (test sessions), with many snapshot seeds, against
Dynamo's built-in KV router on the same seeds (paired). Steady state = arrivals 300 s or later
(see warmup_split.py). Besides TTFT it reports where TTFT goes (prefill phase vs decode side), the
cached prefix given up by not picking the most-overlapped worker ("regret"), and how evenly new
prefill work is spread over prefill workers.

    python scripts/steady_screen.py --set calib [--seeds 0-7] [--jobs 8]

Sets: calib (configurations already measured live, to check that the simulator ranks them as live
did), decay, misc. Results: results/c256/steady_screen/<set>.{md,json}.
"""

import argparse
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml

from kvroute import FEATURE_NAMES, sim

import train_steady as ts

CODE = Path(__file__).resolve().parents[1]
LIVE = CODE / "results" / "live_agentx"
OUT = CODE / "results" / "c256" / "steady_screen"


def dyn(**params) -> dict:
    return {"type": "dynamo-default-cost-fn", "parameters": params}


def from_live(run: str) -> dict:
    """The prefill selection a live run used (saved next to its results)."""
    return yaml.safe_load((LIVE / run / "policy.yaml").read_text())["worker_selection"]["prefill"]


WSPT = lambda t: {"router_queue_threshold": t, "router_queue_policy": "wspt"}


def candidates(name: str) -> list[sim.Policy]:
    base = [sim.BASELINES["kv_default"]]
    if name == "calib":
        # Live at 256 sessions, mean / p90 TTFT vs default: credit 32 +5.0% / +12.1%, balanced v4
        # +4.6% / +4.7%, learned v2 +9.6% / +13.2%, queue 16 wspt -2.1% / -1.4%, queue 0 wspt +0.5% / +1.2%.
        return base + [
            sim.Policy("live_credit32", selection=from_live("dynamo_credit32_c256")),
            sim.Policy("live_balanced_v4", selection=from_live("balanced_c256")),
            sim.Policy("live_learned_v2", selection=from_live("learned_c256")),
            sim.Policy("queue16_wspt", router_kwargs=WSPT(16.0)),
            sim.Policy("queue0_wspt", router_kwargs=WSPT(0.0)),
        ]
    if name == "decay":
        return base + [
            sim.Policy(f"credit{c:g}_decay{d:g}", selection=dyn(overlap_score_credit=c, overlap_score_credit_decay=d))
            for c in (1.0, 2.0, 4.0) for d in (0.25, 1.0, 4.0)
        ]
    if name == "paths":
        # The same default cost reached three ways: built in, through the policy YAML, and as the
        # cs221-learned-cost plugin's linear form. Any gap is a cost of the path, not of the policy.
        return base + [
            sim.Policy("yaml_default", selection=dyn()),
            sim.learned("plugin_default_equivalent", ts.default_equivalent()),
        ]
    if name == "progress":
        # Progress-aware prefill load: the router decays the oldest in-flight prefill with the
        # mocker's timing instead of counting its full tokens until it completes.
        prog = {"router_prefill_load_model": "ais"}
        return base + [
            sim.Policy("progress", router_kwargs=prog),
            sim.Policy("progress_credit1.5", selection=dyn(overlap_score_credit=1.5), router_kwargs=prog),
            sim.Policy("progress_credit2", selection=dyn(overlap_score_credit=2.0), router_kwargs=prog),
            sim.Policy("progress_queue0_wspt", router_kwargs={**prog, **WSPT(0.0)}),
        ]
    if name == "eft":
        # Router-queue ordering with progress-aware load and a busy threshold: WSPT (shortest
        # first, no aging) vs EFT (earliest ideal finish: arrival + own prefill time).
        prog = {"router_prefill_load_model": "ais"}
        q = lambda t, pol: {**prog, "router_queue_threshold": t, "router_queue_policy": pol}
        return base + [sim.Policy(f"progress_busy{t:g}_{pol}", router_kwargs=q(t, pol))
                       for t in (0.0, 0.25) for pol in ("wspt", "eft")]
    if name == "bypass":
        # The best setting so far (progress-aware load, busy threshold 0.25, WSPT) with large
        # requests exempt from the router queue: a request with at least N uncached prompt tokens
        # is routed at once even while every prefill worker is busy.
        prog = {"router_prefill_load_model": "ais", **WSPT(0.25)}
        env = lambda n: {"DYN_ROUTER_QUEUE_BYPASS_MIN_UNCACHED_TOKENS": n}
        return base + [
            sim.Policy("progress_busy0.25_wspt", router_kwargs=prog),
            *[sim.Policy(f"progress_busy0.25_wspt_bypass{n // 1000}k", router_kwargs=prog, env=env(n))
              for n in (8_000, 16_000, 32_000, 64_000)],
        ]
    if name == "hiconc":
        # For higher session counts (--lanes): the bypass set plus attribution arms (progress-aware
        # load alone, and with the busy threshold but FCFS order).
        prog = {"router_prefill_load_model": "ais"}
        return candidates("bypass") + [
            sim.Policy("progress", router_kwargs=prog),
            sim.Policy("progress_busy0.25_fcfs", router_kwargs={**prog, "router_queue_threshold": 0.25}),
        ]
    if name == "store":
        # Router settings with and without a KV store tier (run with --store-tokens/--peer-fetch).
        prog = {"router_prefill_load_model": "ais"}
        return base + [
            sim.Policy("progress", router_kwargs=prog),
            sim.Policy("progress_busy0.25_fcfs", router_kwargs={**prog, "router_queue_threshold": 0.25}),
            sim.Policy("progress_busy0.25_wspt_bypass64k", router_kwargs={**prog, **WSPT(0.25)},
                       env={"DYN_ROUTER_QUEUE_BYPASS_MIN_UNCACHED_TOKENS": 64_000}),
        ]
    if name == "yaml_idle":
        # Does idle-first (busy threshold 0) still apply when a policy YAML is given? Dynamo builds
        # the threshold-only profile only when no configured profile applies.
        prog_idle = {"router_prefill_load_model": "ais", **WSPT(0.0)}
        return base + [
            sim.Policy("progress_idle_first", router_kwargs=prog_idle),
            sim.Policy("yaml_default+progress_idle_first", selection=dyn(), router_kwargs=prog_idle),
            sim.Policy("plugin_default+progress_idle_first",
                       selection={"type": "cs221-learned-cost", "parameters": ts.default_equivalent()},
                       router_kwargs=prog_idle),
        ]
    if name == "busy":
        # Busy penalty: Dynamo's default cost (plugin form) plus beta thousand tokens when the worker
        # has prefill in flight, on top of the progress-aware load. beta 0 = progress only; a large
        # beta approaches idle-first, which never joins a busy worker.
        prog = {"router_prefill_load_model": "ais"}

        def busy(beta: float) -> dict:
            p = ts.default_equivalent()
            p["layers"][0]["weight"][0][FEATURE_NAMES.index("busy")] = beta
            return p

        return base + [
            sim.Policy("progress", router_kwargs=prog),
            sim.Policy("progress_idle_first", router_kwargs={**prog, **WSPT(0.0)}),
            *[sim.Policy(f"progress_busy{b:g}k", selection={"type": "cs221-learned-cost", "parameters": busy(b)},
                         router_kwargs=prog) for b in (0.0, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0)],
        ]
    if name == "progress2":
        # Around the progress-aware load: how busy a worker may be before selection skips it
        # (busy threshold, as a fraction of the 8192-token prefill budget), and the cache/load
        # exchange rate once the load estimate is accurate.
        prog = {"router_prefill_load_model": "ais"}
        return base + [
            sim.Policy("progress", router_kwargs=prog),
            *[sim.Policy(f"progress_busy{t:g}_wspt", router_kwargs={**prog, **WSPT(t)}) for t in (0.0, 0.25, 1.0, 4.0)],
            sim.Policy("progress_busy0_fcfs", router_kwargs={**prog, "router_queue_threshold": 0.0}),
            *[sim.Policy(f"progress_credit{c:g}", selection=dyn(overlap_score_credit=c), router_kwargs=prog) for c in (0.75, 0.9)],
            *[sim.Policy(f"progress_load{s:g}", selection=dyn(prefill_load_scale=s), router_kwargs=prog) for s in (0.8, 1.25)],
        ]
    if name == "misc":
        return base + [
            *[sim.Policy(f"load_scale{s:g}", selection=dyn(prefill_load_scale=s)) for s in (0.75, 1.25, 1.5)],
            *[sim.Policy(f"credit{c:g}", selection=dyn(overlap_score_credit=c)) for c in (1.25, 1.5, 2.0)],
            *[sim.Policy(f"req_weight{w:g}", selection=dyn(decode_active_request_weight=w)) for w in (16.0, 64.0, 256.0)],
        ]
    raise SystemExit(f"unknown set {name}")


def evaluate(job):
    name, policy, seed, lanes, prefill_workers, decode_workers, store_tokens, peer_fetch = job
    topology = sim.Topology(prefill_workers, decode_workers, ts.KV, store_tokens, peer_fetch=peer_fetch)
    out = sim.run(str(ts.TEST), policy, topology=topology,
                  lanes=lanes,
                  trace_format="weka", agentic_profile=ts.PROFILE, agentic_warmup=True, kv_event_lag_ms=ts.LAG_MS,
                  snapshot_seed=seed, workdir="/tmp/kvroute_steady_screen")
    reqs = out["requests"]
    t0 = min(r["arrival_ms"] for r in reqs)
    steady = [r for r in reqs if r["arrival_ms"] - t0 >= ts.STEADY_FROM_S * 1e3 and r["ttft_ms"] is not None
              and r["prefill_done_ms"] is not None]
    a = lambda key: np.array([r[key] for r in steady], dtype=float)
    ttft = a("ttft_ms")
    prefill = a("prefill_done_ms") - a("prefill_admit_ms")
    decode_side = a("first_token_ms") - a("prefill_done_ms")
    uncached = a("input_length") - a("reused_input_tokens")
    regret = np.array([r["regret_tokens"] or 0 for r in steady], dtype=float)
    queue_wait = np.array([r.get("queue_wait_ms") or 0.0 for r in steady], dtype=float)
    large = uncached >= 32_000
    per_worker = np.bincount([r["prefill_worker"] for r in steady], weights=uncached, minlength=prefill_workers)
    return name, seed, {
        "n": len(steady), "mean": ttft.mean(), "p50": np.percentile(ttft, 50), "p90": np.percentile(ttft, 90),
        "p99": np.percentile(ttft, 99), "req_s": out["metrics"]["req_s"], "prefill_ms": prefill.mean(),
        "decode_side_ms": decode_side.mean(), "uncached_k": uncached.mean() / 1e3,
        "regret_pct": regret.sum() / max(uncached.sum(), 1) * 100, "worker_cv": per_worker.std() / per_worker.mean(),
        "queued_pct": (queue_wait > 0).mean() * 100, "queue_wait_ms": queue_wait.mean(),
        "large_queue_wait_ms": queue_wait[large].mean() if large.any() else 0.0,
    }


def parse_seeds(text: str) -> list[int]:
    if "-" in text:
        lo, hi = map(int, text.split("-"))
        return list(range(lo, hi + 1))
    return [int(s) for s in text.split(",")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True)
    ap.add_argument("--seeds", default="0-7")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--lanes", type=int, default=ts.LANES, help="concurrent AgentX sessions")
    ap.add_argument("--prefill", type=int, default=ts.PREFILL, help="prefill workers")
    ap.add_argument("--decode", type=int, default=ts.DECODE, help="decode workers")
    ap.add_argument("--store-tokens", type=int, default=None,
                    help="host KV tier per prefill worker, tokens (default: none, device-only reuse)")
    ap.add_argument("--peer-fetch", action="store_true",
                    help="KVCR: prefill workers pull a missing prefix from a peer instead of recomputing")
    a = ap.parse_args()
    tag = a.set if a.lanes == ts.LANES else f"{a.set}_l{a.lanes}"
    if (a.prefill, a.decode) != (ts.PREFILL, ts.DECODE):
        tag += f"_{a.prefill}p{a.decode}d"
    if a.store_tokens is not None:
        tag += f"_store{a.store_tokens // 1_000_000}m"
    if a.peer_fetch:
        tag += "_pull"
    seeds = parse_seeds(a.seeds)
    pols = candidates(a.set)
    jobs = [(p.name, p, s, a.lanes, a.prefill, a.decode, a.store_tokens, a.peer_fetch) for p in pols for s in seeds]
    with ProcessPoolExecutor(a.jobs, mp_context=mp.get_context("spawn")) as pool:
        res = list(pool.map(evaluate, jobs))
    by = {(n, s): m for n, s, m in res}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{tag}.json").write_text(json.dumps({f"{n}|{s}": m for (n, s), m in by.items()}, indent=1))
    rel = ["mean", "p50", "p90", "p99", "req_s"]
    absl = ["prefill_ms", "decode_side_ms", "uncached_k", "regret_pct", "worker_cv", "queued_pct", "queue_wait_ms",
            "large_queue_wait_ms"]
    base = {k: np.mean([by[("kv_default", s)][k] for s in seeds]) for k in rel + absl}
    lines = [f"# Steady-state screen `{a.set}`: AgentX test sessions, {a.lanes} sessions, {a.prefill}P/{a.decode}D, "
             f"{'host KV tier ' + str(a.store_tokens // 1_000_000) + 'M tokens per prefill worker, ' if a.store_tokens else ''}"
             f"{'KVCR peer pulls, ' if a.peer_fetch else ''}"
             f"seeds {seeds[0]}-{seeds[-1]}", "",
             "TTFT and req/s: change vs the built-in KV router on the same seed, mean over seeds (min..max), "
             "and how many seeds improved. Other columns: absolute means.", "",
             f"kv_default: TTFT mean {base['mean']:.1f} / p50 {base['p50']:.1f} / p90 {base['p90']:.1f} / "
             f"p99 {base['p99']:.0f} ms, {base['req_s']:.2f} req/s", "",
             "| policy | " + " | ".join(rel) + " | prefill ms | decode side ms | uncached k/req | regret % | worker CV | queued % | "
             "queue wait ms | queue wait ms, >=32k uncached |",
             "|---" * (len(rel) + 9) + "|"]
    rows = []
    for p in pols:
        cells = []
        for k in rel:
            d = np.array([(by[(p.name, s)][k] / by[("kv_default", s)][k] - 1) * 100 for s in seeds])
            better = int((d > 0).sum()) if k == "req_s" else int((d < 0).sum())
            cells.append(f"{d.mean():+.1f}% ({d.min():+.1f}..{d.max():+.1f}) {better}/{len(seeds)}")
        m = {k: np.mean([by[(p.name, s)][k] for s in seeds]) for k in absl}
        mean_d = np.mean([by[(p.name, s)]["mean"] / by[("kv_default", s)]["mean"] - 1 for s in seeds])
        rows.append((mean_d, f"| {p.name} | " + " | ".join(cells) +
                     f" | {m['prefill_ms']:.1f} | {m['decode_side_ms']:.1f} | {m['uncached_k']:.2f} | "
                     f"{m['regret_pct']:.1f} | {m['worker_cv']:.3f} | {m['queued_pct']:.2f} | "
                     f"{m['queue_wait_ms']:.1f} | {m['large_queue_wait_ms']:.1f} |"))
    lines += [r for _, r in sorted(rows, key=lambda x: x[0])]
    (OUT / f"{tag}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
