"""Evaluate routing policies on the held-out AgentX sessions at 256 sessions, steady state, against
Dynamo's built-in KV router (same simulator settings as train_steady.py).

    python scripts/eval_steady.py OUT.md name=model.json [name=model.json ...] [--seeds 0,1,2,3]

`default_equivalent` (the plugin's linear form of Dynamo's default cost) is always included, so the
effect of re-implementing the default can be told apart from the effect of learned weights.
"""

import argparse
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from kvroute import sim

import train_steady as ts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("models", nargs="*")
    ap.add_argument("--seeds", default="0,1,2,3")
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    seeds = [int(s) for s in a.seeds.split(",")]
    pols = [sim.BASELINES["kv_default"], sim.learned("default_equivalent", ts.default_equivalent())]
    for spec in a.models:
        name, path = spec.split("=", 1)
        pols.append(sim.learned(name, json.loads(Path(path).read_text())))
    with ProcessPoolExecutor(a.jobs, mp_context=mp.get_context("spawn")) as pool:
        res = ts.run_all(pool, pols, ts.TEST, seeds)
    keys = ["req_s", "mean", "p50", "p90", "p99", "all_mean", "all_p90"]
    lines = [f"# Held-out AgentX sessions, {ts.LANES} sessions, {ts.PREFILL}P/{ts.DECODE}D, seeds {seeds}", "",
             f"Steady state = arrivals at {ts.STEADY_FROM_S} s or later; `all_*` = every request. "
             "Change vs Dynamo's built-in KV router per seed, averaged (min..max).", "",
             "| policy | " + " | ".join(keys) + " | reuse | share CV |", "|---" * (len(keys) + 3) + "|"]
    for pol, rows in zip(pols, res):
        cells = []
        for k in keys:
            d = [(r[k] / b[k] - 1) * 100 for r, b in zip(rows, res[0])]
            cells.append(f"{np.mean(d):+.1f}% ({min(d):+.1f}..{max(d):+.1f})")
        lines.append(f"| {pol.name} | " + " | ".join(cells) +
                     f" | {np.mean([r['reuse'] for r in rows]):.3f} | {np.mean([r['share_cv'] for r in rows]):.2f} |")
    b = {k: np.mean([r[k] for r in res[0]]) for k in keys}
    lines += ["", "kv_default absolute (mean over seeds): " + ", ".join(f"{k} {v:.2f}" for k, v in b.items())]
    Path(a.out).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
