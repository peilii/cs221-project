"""When does a KV store tier pay off? Default router, AgentX, steady state, paired seeds.

Each row is a prefill-side KV tier configuration on one P/D topology, compared with the same topology
without any tier (device-only prefix reuse). Tiers: a host (G2) cache per prefill worker, and KVCR
peer pulls (a worker copies a prefix another worker holds instead of recomputing it).

    python scripts/offload_screen.py --seeds 0-3 --jobs 4

Results: results/c256/offload_screen.{md,json}.
"""

import argparse
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from kvroute import sim

import train_steady as ts

OUT = Path(__file__).resolve().parents[1] / "results" / "c256"
LANES = 512
HOST = 32_000_000

# (label, prefill workers, decode workers, Topology overrides); the first row of each topology is its
# device-only baseline.
ROWS = [
    ("8P/6D none", 8, 6, {}),
    ("8P/6D host", 8, 6, dict(store_tokens=HOST)),
    *[(f"8P/6D host+pull {g:g} GB/s", 8, 6, dict(store_tokens=HOST, peer_fetch=True, pull_gbps=g))
      for g in (1.0, 3.0, 10.0, 20.0, 50.0)],
    *[(f"8P/6D host+pull 50 GB/s, {ms:g} ms", 8, 6, dict(store_tokens=HOST, peer_fetch=True, pull_latency_ms=ms))
      for ms in (20.0, 100.0)],
    ("6P/6D none", 6, 6, {}),
    *[(f"6P/6D host h2d {g:g} GB/s", 6, 6, dict(store_tokens=HOST, host_h2d_gbps=g)) for g in (4.0, 32.0)],
    ("6P/6D host+pull 50 GB/s", 6, 6, dict(store_tokens=HOST, peer_fetch=True)),
    ("12P/6D none", 12, 6, {}),
    ("12P/6D host+pull 50 GB/s", 12, 6, dict(store_tokens=HOST, peer_fetch=True)),
]


def evaluate(job):
    label, p, d, over, seed = job
    out = sim.run(str(ts.TEST), sim.BASELINES["kv_default"], topology=sim.Topology(p, d, ts.KV, **over), lanes=LANES,
                  trace_format="weka", agentic_profile=ts.PROFILE, agentic_warmup=True, kv_event_lag_ms=ts.LAG_MS,
                  snapshot_seed=seed, workdir="/tmp/kvroute_offload_screen")
    reqs = out["requests"]
    t0 = min(r["arrival_ms"] for r in reqs)
    st = [r for r in reqs if r["arrival_ms"] - t0 >= ts.STEADY_FROM_S * 1e3 and r["ttft_ms"] is not None
          and r["prefill_done_ms"] is not None]
    a = lambda key: np.array([r[key] for r in st], dtype=float)
    ttft = a("ttft_ms")
    return label, seed, {
        "mean": ttft.mean(), "p90": np.percentile(ttft, 90), "p99": np.percentile(ttft, 99),
        "req_s": out["metrics"]["req_s"], "prefill_ms": (a("prefill_done_ms") - a("prefill_admit_ms")).mean(),
        "recomputed_k": (a("input_length") - a("reused_input_tokens")).mean() / 1e3,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0-3")
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    lo, hi = map(int, a.seeds.split("-"))
    seeds = list(range(lo, hi + 1))
    jobs = [(label, p, d, over, s) for label, p, d, over in ROWS for s in seeds]
    with ProcessPoolExecutor(a.jobs, mp_context=mp.get_context("spawn")) as pool:
        res = list(pool.map(evaluate, jobs))
    by = {(label, s): m for label, s, m in res}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "offload_screen.json").write_text(json.dumps({f"{k[0]}|{k[1]}": v for k, v in by.items()}, indent=1))
    lines = [f"# KV store tier vs device-only reuse: default router, AgentX test sessions, {LANES} sessions, "
             f"seeds {seeds[0]}-{seeds[-1]}", "",
             "TTFT and req/s: change vs the same topology without a tier, mean over seeds (seeds improved). "
             "Absolute: mean TTFT, prefill engine time, recomputed tokens per request. Qwen3-32B bf16 KV "
             "(256 KiB/token); host tier 32M tokens per prefill worker.", "",
             "| tier | mean | p90 | p99 | req/s | mean TTFT ms | prefill ms | recomputed k/req |", "|---" * 8 + "|"]
    base = None
    for label, p, d, over in ROWS:
        if not over:
            base = label
        cells = []
        for k in ("mean", "p90", "p99", "req_s"):
            dlt = np.array([(by[(label, s)][k] / by[(base, s)][k] - 1) * 100 for s in seeds])
            better = int((dlt > 0).sum()) if k == "req_s" else int((dlt < 0).sum())
            cells.append(f"{dlt.mean():+.1f}% ({better}/{len(seeds)})")
        m = {k: np.mean([by[(label, s)][k] for s in seeds]) for k in ("mean", "prefill_ms", "recomputed_k")}
        lines.append(f"| {label} | " + " | ".join(cells) + f" | {m['mean']:.0f} | {m['prefill_ms']:.0f} | {m['recomputed_k']:.2f} |")
    (OUT / "offload_screen.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
