"""Pick a balanced prefill/decode split for a Mooncake trace.

For a fixed number of workers, a split is balanced when the prefill pool and the decode pool run
out of capacity at about the same arrival rate. This sweeps the split and the arrival rate with
Dynamo's default router on training windows only (the held-out windows stay untouched), and
reports for each split the highest rate at which TTFT stays flat over the window, plus which side
of the request grows from that rate to the next one: the prefill side (arrival to KV ready on the
prefill worker) or the decode side (KV ready to first token, which includes waiting for decode
admission).

    python scripts/mooncake_topology.py --trace toolagent --total 30

Results: results/mooncake/<trace>/topology/{results.json, TOPOLOGY.md}.
"""

import argparse
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from kvroute import sim

ROOT = Path(__file__).resolve().parents[1]
TRACES = Path.home() / "workspace/mooncake/main/FAST25-release/traces"
# TTFT of the last fifth of arrivals over the first fifth; above this the queue grows during the window.
STABLE_GROWTH = 1.5


def run_job(job: dict) -> dict:
    out = sim.run(job["trace"], sim.BASELINES["kv_default"], topology=sim.Topology(job["p"], job["d"]),
                  speed=job["speed"], workdir="/tmp/kvroute_mooncake_topology")
    reqs = sorted((r for r in out["requests"] if r["ttft_ms"] is not None), key=lambda r: r["arrival_ms"])
    fifths = np.array_split([r["ttft_ms"] for r in reqs], 5)
    pre = [r["prefill_done_ms"] - r["arrival_ms"] for r in reqs if r["prefill_done_ms"] is not None]
    dec = [r["first_token_ms"] - r["prefill_done_ms"] for r in reqs
           if r["prefill_done_ms"] is not None and r["first_token_ms"] is not None]
    itl = [(r["done_ms"] - r["first_token_ms"]) / (r["output_length"] - 1) for r in reqs
           if r["first_token_ms"] is not None and r["output_length"] > 1]
    return {**{k: job[k] for k in ("p", "d", "speed", "start")},
            "mean_ttft_ms": float(np.mean([r["ttft_ms"] for r in reqs])),
            "growth": float(np.mean(fifths[-1]) / np.mean(fifths[0])),
            "prefill_side_ms": float(np.mean(pre)), "decode_side_ms": float(np.mean(dec)),
            "itl_ms": float(np.mean(itl)), "done": len(reqs), "n": len(out["requests"])}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", default="toolagent")
    ap.add_argument("--starts", type=int, nargs="+", default=[0, 4000], help="training windows")
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--total", type=int, default=30)
    ap.add_argument("--prefill", type=int, nargs="+", default=[8, 10, 12, 14, 16, 18, 20, 22, 24])
    ap.add_argument("--speeds", type=float, nargs="+", default=[8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32])
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--report-only", action="store_true", help="rebuild TOPOLOGY.md from results.json")
    args = ap.parse_args()

    out = ROOT / "results/mooncake" / args.trace / "topology"
    out.mkdir(parents=True, exist_ok=True)
    windows = {s: sim.slice_trace(TRACES / f"{args.trace}_trace.jsonl", out / f"train_window_{s}.jsonl", s, args.n)
               for s in args.starts}
    if args.report_only:
        results = json.loads((out / "results.json").read_text())
    else:
        jobs = [{"trace": str(windows[s]), "p": p, "d": args.total - p, "speed": v, "start": s}
                for p in args.prefill for v in args.speeds for s in args.starts]
        with ProcessPoolExecutor(max_workers=args.jobs, mp_context=mp.get_context("spawn")) as pool:
            results = list(pool.map(run_job, jobs))
        (out / "results.json").write_text(json.dumps(results, indent=1))

    lines = [f"# Balanced prefill/decode split: Mooncake {args.trace}, {args.total} workers, Dynamo default router\n",
             f"Training windows {args.starts} x {args.n} requests. Stable: in every window, TTFT of the last fifth of "
             f"arrivals is below {STABLE_GROWTH}x that of the first fifth. Mean TTFT splits into a prefill side (arrival "
             "to KV ready on the prefill worker) and a decode side (KV ready to first token, including the wait for a "
             "decode slot); the growth columns show how much each side grows from the highest stable rate to the first "
             "unstable one. Bottleneck: the side that grows more, or both when the smaller growth is at least half "
             "the larger.\n",
             "| split | highest stable rate | mean TTFT there (ms) | prefill / decode side there (ms) | ITL there (ms) | first unstable rate | prefill side growth (ms) | decode side growth (ms) | bottleneck |",
             "|---|---|---|---|---|---|---|---|---|"]
    for p in args.prefill:
        by_speed = {v: [r for r in results if r["p"] == p and r["speed"] == v] for v in args.speeds}
        stable = [v for v in args.speeds if all(r["growth"] < STABLE_GROWTH and r["done"] == r["n"] for r in by_speed[v])]
        best = max(stable, default=None)
        over = min((v for v in args.speeds if v not in stable and (best is None or v > best)), default=None)
        avg = lambda v, k: np.mean([r[k] for r in by_speed[v]])
        cells = [f"{p}P/{args.total - p}D",
                 f"{best:g}x" if best else "none",
                 f"{avg(best, 'mean_ttft_ms'):.0f}" if best else "",
                 f"{avg(best, 'prefill_side_ms'):.0f} / {avg(best, 'decode_side_ms'):.0f}" if best else "",
                 f"{avg(best, 'itl_ms'):.1f}" if best else ""]
        if over is not None and best is not None:
            pre = avg(over, "prefill_side_ms") - avg(best, "prefill_side_ms")
            dec = avg(over, "decode_side_ms") - avg(best, "decode_side_ms")
            side = "both" if min(pre, dec) >= 0.5 * max(pre, dec) else ("prefill" if pre > dec else "decode")
            cells += [f"{over:g}x", f"{pre:+.0f}", f"{dec:+.0f}", side]
        else:
            cells += [f"{over:g}x" if over else "", "", "", ""]
        lines.append("| " + " | ".join(cells) + " |")
    text = "\n".join(lines) + "\n"
    (out / "TOPOLOGY.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
