"""Default router at one session count over P/D topologies: per-role utilization and where TTFT goes."""
import sys
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import numpy as np
sys.path.insert(0, "/home/peili/workspace/stanford/cs221/project/code/scripts")
from kvroute import sim
import train_steady as ts
KV = 16e6

def job(args):
    lanes, p, d, seed = args
    out = sim.run(str(ts.TEST), sim.BASELINES["kv_default"], topology=sim.Topology(p, d, ts.KV), lanes=lanes,
                  trace_format="weka", agentic_profile=ts.PROFILE, agentic_warmup=True, kv_event_lag_ms=ts.LAG_MS,
                  snapshot_seed=seed, workdir=f"/tmp/kvroute_topo_{lanes}_{p}_{d}_{seed}")
    R = [r for r in out["requests"] if r["ttft_ms"] is not None and r["prefill_done_ms"] is not None]
    t0 = min(r["arrival_ms"] for r in R); lo, hi = t0 + 300e3, t0 + 600e3; T = (hi - lo) / 1e3
    st = [r for r in R if lo <= r["arrival_ms"] < hi]
    a = lambda k: np.array([r[k] for r in st], dtype=float)
    ttft = a("ttft_ms")
    prefill_util = (a("prefill_done_ms") - a("prefill_admit_ms")).sum() / 1e3 / T / p
    grid = np.arange(lo, hi, 1000.0); kv = np.zeros(len(grid))
    for r in R:
        if r["decode_admit_ms"] is None or r["done_ms"] is None: continue
        kv[np.searchsorted(grid, r["decode_admit_ms"]):np.searchsorted(grid, r["done_ms"])] += r["input_length"] + r["output_length"]
    dwait = a("decode_admit_ms") - a("prefill_done_ms")
    return (f"{lanes:5d} {p:3d}P/{d:<2d}D  req/s {len(st)/T:6.2f}  TTFT mean {ttft.mean():8.0f} p90 {np.percentile(ttft,90):8.0f} "
            f"p99 {np.percentile(ttft,99):8.0f} | prefill util {prefill_util*100:5.1f}%  engine ms {(a('prefill_done_ms')-a('prefill_admit_ms')).mean():6.0f} "
            f"| decode KV {kv.mean()/(d*KV)*100:5.1f}% (p95 {np.percentile(kv,95)/(d*KV)*100:5.1f}%)  decode wait ms {dwait.mean():7.0f}  "
            f"out tok/s/decode-worker {a('output_length').sum()/T/d:6.0f}")

if __name__ == "__main__":
    lanes = int(sys.argv[1]); seed = int(sys.argv[2])
    grid = [(lanes, p, d, seed) for p, d in [tuple(map(int, x.split("x"))) for x in sys.argv[3].split(",")]]
    with ProcessPoolExecutor(4, mp_context=mp.get_context("spawn")) as ex:
        for line in ex.map(job, grid):
            print(line, flush=True)
