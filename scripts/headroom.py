"""How much room is there for routing at 256 AgentX sessions? Compares Dynamo's default KV router
against idealised settings (twice the prefill workers, twice the KV cache, no KV-event lag) and
other routers, on steady-state TTFT: requests arriving 300 s or later, after the simulator's
start-up congestion (see warmup_split.py).

    python scripts/headroom.py [--seeds 0,1]
"""

import argparse
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from kvroute import sim

import c256_screen as screen

STEADY_FROM_S = 300
BASE = dict(prefill=20, decode=10, kv=16_000_000, lag=50.0)
ARMS = [
    ("kv_default", sim.BASELINES["kv_default"], {}),
    ("2x prefill workers", sim.BASELINES["kv_default"], {"prefill": 40}),
    ("2x KV cache", sim.BASELINES["kv_default"], {"kv": 32_000_000}),
    ("no KV-event lag", sim.BASELINES["kv_default"], {"lag": 0.0}),
    ("least_loaded", sim.BASELINES["least_loaded"], {}),
    ("two_tier", sim.BASELINES["two_tier"], {}),
    ("round_robin", sim.BASELINES["round_robin"], {"lag": None}),  # the replay supports KV-event lag only for kv_router
]


def job(spec):
    idx, seed = spec
    name, pol, over = ARMS[idx]
    c = {**BASE, **over}
    out = sim.run(str(screen.AGX), pol, topology=sim.Topology(c["prefill"], c["decode"], c["kv"]), lanes=256,
                  trace_format="weka", agentic_profile=screen.PROF, agentic_warmup=True, kv_event_lag_ms=c["lag"],
                  snapshot_seed=seed, workdir="/tmp/kvroute_c256")
    reqs = out["requests"]
    t0 = min(r["arrival_ms"] for r in reqs)
    t = np.array([r["ttft_ms"] for r in reqs if r["arrival_ms"] - t0 >= STEADY_FROM_S * 1e3 and r["ttft_ms"] is not None],
                 dtype=float)
    t = t[~np.isnan(t)]
    return spec, {"n": len(t), "mean": t.mean(), "p50": np.percentile(t, 50), "p90": np.percentile(t, 90),
                  "p99": np.percentile(t, 99), "req_s": out["metrics"]["req_s"], "reuse": out["metrics"]["prefix_reuse"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1")
    seeds = [int(s) for s in ap.parse_args().seeds.split(",")]
    specs = [(i, s) for s in seeds for i in range(len(ARMS))]
    with ProcessPoolExecutor(6, mp_context=mp.get_context("spawn")) as ex:
        res = dict(ex.map(job, specs))
    keys = ["req_s", "mean", "p50", "p90", "p99"]
    base = {k: np.mean([res[(0, s)][k] for s in seeds]) for k in keys}
    print(f"steady state (arrivals >= {STEADY_FROM_S} s), seeds {seeds}; kv_default absolute: req/s {base['req_s']:.2f}, "
          f"TTFT mean {base['mean']:.0f} / p50 {base['p50']:.0f} / p90 {base['p90']:.0f} / p99 {base['p99']:.0f} ms")
    print("| setting | req/s | TTFT mean | p50 | p90 | p99 | reuse |\n|---|---|---|---|---|---|---|")
    for i, (name, _, _) in enumerate(ARMS):
        rel = [np.mean([res[(i, s)][k] / res[(0, s)][k] - 1 for s in seeds]) * 100 for k in keys]
        reuse = np.mean([res[(i, s)]["reuse"] for s in seeds])
        print(f"| {name} | " + " | ".join(f"{v:+.1f}%" for v in rel) + f" | {reuse:.3f} |")


if __name__ == "__main__":
    main()
