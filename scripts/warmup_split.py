"""Split simulator TTFT by arrival time, to see whether a setting's gain comes from the warm-up burst
(which AIPerf's live measurement excludes) or from the steady state.

    python scripts/warmup_split.py [--seeds 0,1] [--policies kv_default,queue_0_wspt]
"""

import argparse
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from kvroute import sim

import c256_screen as screen

WINDOWS_S = [(0, 60), (60, 120), (120, 300), (300, 1e9)]


def job(spec):
    name, seed = spec
    pol = next(p for p in screen.CANDIDATES_ROUND2 + screen.CANDIDATES_ROUND3 if p.name == name)
    out = sim.run(str(screen.AGX), pol, topology=sim.Topology(20, 10, 16_000_000), lanes=256, trace_format="weka",
                  agentic_profile=screen.PROF, agentic_warmup=True, kv_event_lag_ms=50.0, snapshot_seed=seed,
                  workdir="/tmp/kvroute_c256")
    reqs = out["requests"]
    t0 = min(r["arrival_ms"] for r in reqs)
    rows = {}
    for lo, hi in [(None, None)] + WINDOWS_S:
        sel = [r["ttft_ms"] for r in reqs if lo is None or lo * 1e3 <= r["arrival_ms"] - t0 < hi * 1e3]
        t = np.array([v if v is not None else np.nan for v in sel], dtype=float)
        ok = t[~np.isnan(t)]  # requests still in flight when the replay stops have no TTFT
        rows["all" if lo is None else f"{lo}-{hi if hi < 1e8 else 'end'}s"] = (
            len(ok), float(ok.mean()), float(np.percentile(ok, 50)), float(np.percentile(ok, 90)), len(t) - len(ok))
    return spec, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--policies", default="kv_default,queue_0_wspt")
    a = ap.parse_args()
    specs = [(p, int(s)) for p in a.policies.split(",") for s in a.seeds.split(",")]
    with ProcessPoolExecutor(min(4, len(specs)), mp_context=mp.get_context("spawn")) as ex:
        res = dict(ex.map(job, specs))
    pols = a.policies.split(",")
    for seed in a.seeds.split(","):
        base = res[(pols[0], int(seed))]
        print(f"\nseed {seed}: requests, TTFT mean / p50 / p90 (ms); others relative to {pols[0]}")
        for w in base:
            line = f"  {w:<10} {pols[0]}: n={base[w][0]:5d} (no TTFT {base[w][4]:3d}) {base[w][1]:7.0f} {base[w][2]:7.0f} {base[w][3]:7.0f}"
            for p in pols[1:]:
                r = res[(p, int(seed))][w]
                line += f" | {p}: n={r[0]:5d} " + " ".join(f"{(r[i] / base[w][i] - 1) * 100:+6.1f}%" for i in (1, 2, 3))
            print(line)


if __name__ == "__main__":
    main()
