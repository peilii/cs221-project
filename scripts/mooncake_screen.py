"""Mooncake traces: the learned TTFT router against Dynamo's built-in router and its stronger settings.

The tool-agent MLP (results/toolagent_20p10d/model.json) was first compared only with the built-in KV
router, two_tier and least_loaded, before replay was deterministic. This screen replays the same
held-out windows deterministically and adds the hand-tuned settings found on AgentX: progress-aware
prefill load (`ais`), the router queue with WSPT order, and the queue bypass for large requests. It
also runs the learned selector on top of those settings, since the queue decides when a request is
routed and the selector decides where.

The topology defaults to 18 prefill / 12 decode workers, the balanced split for 30 workers on the
tool-agent trace (scripts/mooncake_topology.py), and the model to the one trained there.

    python scripts/mooncake_screen.py --trace toolagent --speeds 16 20 24 27 30

Results: results/mooncake/<trace>/<P>p<D>d/screen/{results.json, SCREEN.md}; trace windows in
results/mooncake/<trace>/windows/.
"""

import argparse
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from kvroute import sim

ROOT = Path(__file__).resolve().parents[1]
TRACES = Path.home() / "workspace/mooncake/main/FAST25-release/traces"
MODEL = ROOT / "results/mooncake/toolagent/18p12d/train/model.json"
# The same pipeline with collection inside progress-aware load and the router queue (--router-kwargs).
SYSTEM_MODEL = ROOT / "results/mooncake/toolagent/18p12d/train_in_system/model.json"
PROG = {"router_prefill_load_model": "ais"}
QUEUE = {"router_queue_threshold": 0.25, "router_queue_policy": "wspt"}
BYPASS = {"DYN_ROUTER_QUEUE_BYPASS_MIN_UNCACHED_TOKENS": 64_000}
METRICS = ("mean_ttft_ms", "p50_ttft_ms", "p90_ttft_ms", "p99_ttft_ms")


def policies(model: dict, system_model: dict | None = None) -> list[sim.Policy]:
    learned = sim.learned("learned", model).selection
    extra = []
    if system_model is not None:
        extra.append(sim.Policy("learned_in_system", selection=sim.learned("s", system_model).selection,
                                router_kwargs={**PROG, **QUEUE}))
    return [
        sim.BASELINES["kv_default"],
        sim.BASELINES["two_tier"],
        sim.Policy("progress", router_kwargs=PROG),
        sim.Policy("progress_queue_wspt", router_kwargs={**PROG, **QUEUE}),
        sim.Policy("progress_queue_wspt_bypass64k", router_kwargs={**PROG, **QUEUE}, env=BYPASS),
        sim.Policy("learned", selection=learned),
        sim.Policy("learned_progress", selection=learned, router_kwargs=PROG),
        sim.Policy("learned_progress_queue_wspt", selection=learned, router_kwargs={**PROG, **QUEUE}),
        *extra,
    ]


def run_job(job: dict) -> dict:
    t0 = time.time()
    out = sim.run(job["trace"], job["policy"], topology=sim.Topology(job["p"], job["d"]), speed=job["speed"],
                  workdir=job["workdir"])
    reqs = out.pop("requests")
    waits = [r["queue_wait_ms"] or 0.0 for r in reqs]
    out["metrics"]["queued_pct"] = 100 * float(np.mean([w > 0 for w in waits]))
    out["metrics"]["uncached_k"] = float(np.mean([r["input_length"] - r["reused_input_tokens"] for r in reqs])) / 1e3
    out["metrics"]["done"] = sum(r["ttft_ms"] is not None for r in reqs)
    # Overload check: mean TTFT of the last fifth of arrivals over the first fifth. Near 1 when prefill
    # keeps up; it grows with the window length when arrivals exceed prefill capacity.
    done = sorted((r for r in reqs if r["ttft_ms"] is not None), key=lambda r: r["arrival_ms"])
    fifths = np.array_split([r["ttft_ms"] for r in done], 5)
    out["metrics"]["growth"] = float(np.mean(fifths[-1]) / np.mean(fifths[0]))
    out.update(window_start=job["start"], wall_s=time.time() - t0)
    return out


def report(results: list[dict], names: list[str], starts: list[int], speeds: list[float], title: str) -> str:
    lines = [f"# {title}\n",
             "Deterministic open-loop replay with mocker workers. Each TTFT cell is the change "
             "against `kv_default` in the same window, averaged over windows (negative is better); "
             "the ms value in brackets is the window-averaged absolute number. TTFT growth: mean TTFT of the last "
             "fifth of arrivals over the first fifth (well above 1: arrivals exceed prefill capacity, so the "
             "numbers depend on the window length).\n"]
    for speed in speeds:
        rows = {(r["policy"], r["window_start"]): r["metrics"] for r in results if r["speed"] == speed}
        lines += [f"\n## {speed:g}x arrival rate\n",
                  "| policy | mean TTFT | p50 | p90 | p99 | worst window (mean) | TTFT growth | prefix reuse | uncached k/req | queued % |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for name in names:
            cells = []
            for m in METRICS:
                d = [rows[name, s][m] / rows["kv_default", s][m] - 1 for s in starts]
                v = np.mean([rows[name, s][m] for s in starts])
                cells.append(f"{np.mean(d) * 100:+.1f}% ({v:.0f})")
            worst = max(rows[name, s]["mean_ttft_ms"] / rows["kv_default", s]["mean_ttft_ms"] - 1 for s in starts)
            avg = lambda k: np.mean([rows[name, s][k] for s in starts])
            lines.append(f"| {name} | " + " | ".join(cells) + f" | {worst * 100:+.1f}% | {avg('growth'):.2f} | "
                         f"{avg('prefix_reuse'):.3f} | {avg('uncached_k'):.2f} | {avg('queued_pct'):.1f} |")
        lines += ["", "Mean TTFT change per window:", "",
                  "| policy | " + " | ".join(str(s) for s in starts) + " |", "|---|" + "---|" * len(starts)]
        for name in names:
            d = [rows[name, s]["mean_ttft_ms"] / rows["kv_default", s]["mean_ttft_ms"] - 1 for s in starts]
            lines.append(f"| {name} | " + " | ".join(f"{x * 100:+.1f}%" for x in d) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", default="toolagent", help="toolagent, conversation or synthetic")
    ap.add_argument("--starts", type=int, nargs="+", default=[12000, 14000, 16000, 18000, 19608])
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--speeds", type=float, nargs="+", default=[16, 20, 24, 27, 30])
    ap.add_argument("--prefill", type=int, default=18)
    ap.add_argument("--decode", type=int, default=12)
    ap.add_argument("--model", default=str(MODEL))
    ap.add_argument("--system-model", default=str(SYSTEM_MODEL), help="'' to skip")
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()

    base = ROOT / "results/mooncake" / args.trace
    out = base / f"{args.prefill}p{args.decode}d" / "screen"
    out.mkdir(parents=True, exist_ok=True)
    system = json.loads(Path(args.system_model).read_text()) if args.system_model else None
    pols = policies(json.loads(Path(args.model).read_text()), system)
    names = [p.name for p in pols]
    trace = TRACES / f"{args.trace}_trace.jsonl"
    if args.report_only:
        results = json.loads((out / "results.json").read_text())
    else:
        jobs = []
        for start in args.starts:
            window = sim.slice_trace(trace, base / "windows" / f"window_{start}.jsonl", start, args.n)
            jobs += [{"trace": str(window), "policy": p, "speed": s, "start": start, "p": args.prefill,
                      "d": args.decode, "workdir": "/tmp/kvroute_mooncake"} for s in args.speeds for p in pols]
        with ProcessPoolExecutor(max_workers=args.jobs, mp_context=mp.get_context("spawn")) as pool:
            results = list(pool.map(run_job, jobs))
        (out / "results.json").write_text(json.dumps(results, indent=1))
    text = report(results, names, args.starts, args.speeds,
                  f"Mooncake {args.trace} trace, {args.prefill}P/{args.decode}D: held-out windows {args.starts} x "
                  f"{args.n} requests, model {Path(args.model).relative_to(ROOT)}")
    (out / "SCREEN.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
