"""Ablation: does retuning prefill_load_scale in Dynamo's default cost close the gap to the learned policy?

Usage: python scripts/ablation_default_scale.py results/eval_toolagent_windows
(expects results/toolagent_20p10d/model.json and the window_*.jsonl files written by `kvroute.cli evaluate`)."""
import json, sys, multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from kvroute import sim
from kvroute.cli import _run_job
def main():
    R = Path(sys.argv[1]); out = R / "tune"; out.mkdir(exist_ok=True)
    model = json.loads((R.parent / "toolagent_20p10d" / "model.json").read_text())
    policies = [sim.BASELINES["kv_default"], sim.learned("learned", model)]
    for s in [0.5, 2.0, 4.0, 8.0]:
        policies.append(sim.Policy(f"default_scale{s:g}", selection={"type": "dynamo-default-cost-fn", "parameters": {"prefill_load_scale": s}}))
    jobs = []
    for start in [12000, 14000, 16000, 18000, 19608]:
        w = R / f"window_{start}.jsonl"
        for speed in [16.0, 24.0, 32.0]:
            for p in policies:
                jobs.append(dict(trace=str(w), policy=p, speed=speed, prefill=20, decode=10, workdir=str(out), start=start))
    with ProcessPoolExecutor(10, mp_context=mp.get_context("spawn")) as pool:
        res = list(pool.map(_run_job, jobs))
    for j, r in zip(jobs, res): r["window_start"] = j["start"]
    (out / "results.json").write_text(json.dumps(res, indent=1))
    names = [p.name for p in policies]
    print("mean TTFT delta vs kv_default, averaged over 5 windows (and p90 delta)")
    print(f"{'speed':>5} " + " ".join(f"{n:>22}" for n in names))
    for speed in [16.0, 24.0, 32.0]:
        cells = []
        for n in names:
            d, d90 = [], []
            for start in [12000, 14000, 16000, 18000, 19608]:
                row = {r["policy"]: r["metrics"] for r in res if r["speed"] == speed and r["window_start"] == start}
                d.append(row[n]["mean_ttft_ms"] / row["kv_default"]["mean_ttft_ms"] - 1)
                d90.append(row[n]["p90_ttft_ms"] / row["kv_default"]["p90_ttft_ms"] - 1)
            cells.append(f"{np.mean(d)*100:+6.1f}% (p90 {np.mean(d90)*100:+6.1f}%)")
        print(f"{speed:>5g} " + " ".join(f"{c:>22}" for c in cells))

if __name__ == '__main__':
    main()
