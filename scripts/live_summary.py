"""Summarize live AgentX runs from AIPerf's per-request records.

    python scripts/live_summary.py results/live_agentx

AIPerf's own summary can be missing when its post-run aggregation times out on a loaded
machine, so every run is summarized the same way from `aiperf/profile_export.jsonl`:
profiling-phase requests that were not cancelled. Throughput uses the profiling window
(first request start to last request end).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


def summarize(run: Path) -> dict | None:
    path = run / "aiperf" / "profile_export.jsonl"
    if not path.exists():
        return None
    ttft, lat, isl, osl, start, end = [], [], [], [], [], []
    cancelled = 0
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            meta, m = r.get("metadata", {}), r.get("metrics", {})
            if meta.get("benchmark_phase") != "profiling":
                continue
            if meta.get("was_cancelled"):
                cancelled += 1
                continue
            if "time_to_first_token" not in m:
                continue
            ttft.append(m["time_to_first_token"]["value"])
            lat.append(m["request_latency"]["value"])
            isl.append(m.get("input_sequence_length", {}).get("value", 0))
            osl.append(m.get("output_sequence_length", {}).get("value", 0))
            start.append(meta["request_start_ns"])
            end.append(meta["request_end_ns"])
    if not ttft:
        return None
    secs = (max(end) - min(start)) / 1e9
    t = np.array(ttft)
    return {
        "requests": len(ttft),
        "cancelled": cancelled,
        "window_s": secs,
        "req_s": len(ttft) / secs,
        "output_tok_s": sum(osl) / secs,
        "input_tok_s": sum(isl) / secs,
        "ttft_mean": float(t.mean()),
        "ttft_p50": float(np.percentile(t, 50)),
        "ttft_p90": float(np.percentile(t, 90)),
        "ttft_p99": float(np.percentile(t, 99)),
        "latency_mean": float(np.mean(lat)),
    }


def main() -> None:
    root = Path(sys.argv[1])
    runs = {p.name: summarize(p) for p in sorted(root.iterdir()) if (p / "aiperf").is_dir()}
    runs = {k: v for k, v in runs.items() if v}
    lines = [
        "| run | requests | req/s | output tok/s | input tok/s | TTFT mean | p50 | p90 | p99 | latency mean |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, s in runs.items():
        lines.append(
            f"| {name} | {s['requests']} | {s['req_s']:.2f} | {s['output_tok_s']:.0f} | {s['input_tok_s'] / 1e3:.0f}k | "
            f"{s['ttft_mean']:.0f} ms | {s['ttft_p50']:.0f} | {s['ttft_p90']:.0f} | {s['ttft_p99']:.0f} | {s['latency_mean'] / 1e3:.1f} s |"
        )
    pairs = sorted({n.split("_", 1)[1] for n in runs})
    lines += ["", "| concurrency | learned vs default: req/s | output tok/s | TTFT mean | TTFT p90 | TTFT p99 |", "|---|---|---|---|---|---|"]
    for c in pairs:
        a, b = runs.get(f"default_{c}"), runs.get(f"learned_{c}")
        if a and b:
            d = lambda k: f"{(b[k] / a[k] - 1) * 100:+.1f}%"
            lines.append(f"| {c} | {d('req_s')} | {d('output_tok_s')} | {d('ttft_mean')} | {d('ttft_p90')} | {d('ttft_p99')} |")
    (root / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    json.dump(runs, open(root / "summary.json", "w"), indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
