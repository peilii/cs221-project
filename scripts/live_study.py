"""Study live AgentX runs: what drives TTFT, how routing quality differs between policies, and
which signals the router does not see today.

    python scripts/live_study.py results/live_agentx

Inputs per run directory: aiperf/profile_export.jsonl (per-request records) and
aiperf/server_metrics_export.csv (frontend + router Prometheus metrics, summarized over the run).
Writes STUDY.md next to the runs.
"""

from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def requests(run: Path) -> list[dict]:
    out, last_end = [], {}
    rows = []
    with open(run / "aiperf" / "profile_export.jsonl") as f:
        for line in f:
            r = json.loads(line)
            meta, m = r["metadata"], r["metrics"]
            if meta.get("was_cancelled") or "time_to_first_token" not in m:
                continue
            rows.append((meta, m))
    # Gap since the previous request of the same conversation ended: long gaps risk eviction.
    rows.sort(key=lambda x: x[0]["request_start_ns"])
    for meta, m in rows:
        conv = meta.get("conversation_id")
        isl = m.get("input_sequence_length", {}).get("value", 0)
        cached = m.get("usage_prompt_cache_read_tokens", {}).get("value")
        gap = (meta["request_start_ns"] - last_end[conv]) / 1e9 if conv in last_end else None
        last_end[conv] = meta["request_end_ns"]
        if meta.get("benchmark_phase") != "profiling":
            continue
        out.append({
            "ttft": m["time_to_first_token"]["value"],
            "isl": isl,
            "cached": cached,
            "uncached": None if cached is None else max(isl - cached, 0),
            "osl": m.get("output_sequence_length", {}).get("value", 0),
            "subagent": (meta.get("agent_depth") or 0) > 0,
            "turn": meta.get("turn_index", 0),
            "gap_s": gap,
            "client_lag_ms": (meta["request_start_ns"] - meta["credit_issued_ns"]) / 1e6,
        })
    return out


def server_metrics(run: Path) -> dict[str, list[dict]]:
    """metric name -> list of {labels, stats} from AIPerf's JSON server-metrics export."""
    path = run / "aiperf" / "server_metrics_export.json"
    if not path.exists():
        return {}
    d = json.load(open(path))
    out = {}
    for name, m in d.get("metrics", {}).items():
        out[name] = [{"type": m.get("type"), "labels": s.get("labels", {}), "stats": s.get("stats", {})}
                     for s in m.get("series", [])]
    return out


def f(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def pct(a, q):
    return float(np.percentile(a, q)) if len(a) else float("nan")


def bucket_table(runs: dict[str, list[dict]], key: str, edges: list[float], label: str) -> list[str]:
    names = list(runs)
    lines = [f"| {label} | " + " | ".join(f"{n}: n / mean / p90 TTFT ms" for n in names) + " |",
             "|" + "---|" * (len(names) + 1)]
    for lo, hi in zip(edges[:-1], edges[1:]):
        cells = []
        for n in names:
            t = [r["ttft"] for r in runs[n] if r[key] is not None and lo <= r[key] < hi]
            cells.append(f"{len(t)} / {np.mean(t):.0f} / {pct(t, 90):.0f}" if t else "0")
        lab = f"{lo:g}–{hi:g}" if np.isfinite(hi) else f"≥{lo:g}"
        lines.append(f"| {lab} | " + " | ".join(cells) + " |")
    return lines


def main() -> None:
    root = Path(sys.argv[1])
    dirs = [p for p in sorted(root.iterdir()) if (p / "aiperf" / "profile_export.jsonl").exists()]
    reqs = {p.name: requests(p) for p in dirs}
    mets = {p.name: server_metrics(p) for p in dirs}
    md = ["# Live AgentX study\n",
          "Profiling-phase requests only (cancelled excluded). Cached tokens are the server-reported `usage_prompt_cache_read_tokens`.\n"]

    # 1. What drives TTFT: correlation of log TTFT with per-request quantities.
    md += ["## 1. What drives TTFT (Spearman rank correlation with TTFT)\n",
           "| run | uncached tokens | input length | cached fraction | output length | sub-agent | turn index | gap since conversation's last request | client send lag |",
           "|---|---|---|---|---|---|---|---|---|"]
    def spearman(a, b):
        a, b = np.asarray(a, float), np.asarray(b, float)
        ok = np.isfinite(a) & np.isfinite(b)
        if ok.sum() < 10:
            return float("nan")
        ra, rb = np.argsort(np.argsort(a[ok])), np.argsort(np.argsort(b[ok]))
        return float(np.corrcoef(ra, rb)[0, 1])
    for n, rs in reqs.items():
        t = [r["ttft"] for r in rs]
        col = lambda k: [np.nan if r[k] is None else float(r[k]) for r in rs]
        frac = [np.nan if r["cached"] is None or not r["isl"] else r["cached"] / r["isl"] for r in rs]
        md.append(f"| {n} | {spearman(t, col('uncached')):+.2f} | {spearman(t, col('isl')):+.2f} | {spearman(t, frac):+.2f} | "
                  f"{spearman(t, col('osl')):+.2f} | {spearman(t, col('subagent')):+.2f} | {spearman(t, col('turn')):+.2f} | "
                  f"{spearman(t, col('gap_s')):+.2f} | {spearman(t, col('client_lag_ms')):+.2f} |")

    # 2. TTFT by request type and by uncached tokens, per run.
    md += ["\n## 2. TTFT by uncached tokens (what the prefill worker actually had to compute)\n"]
    md += bucket_table(reqs, "uncached", [0, 1e3, 4e3, 16e3, 64e3, np.inf], "uncached tokens")
    md += ["\n## 3. TTFT by gap since the conversation's previous request (seconds)\n"]
    md += bucket_table(reqs, "gap_s", [0, 5, 30, 120, 300, np.inf], "gap s")
    md += ["\n## 4. Main agent vs sub-agent, first turn vs later turns\n",
           "| run | main: n / mean / p90 | sub-agent: n / mean / p90 | first turn: n / mean / p90 | cached fraction main / sub-agent |",
           "|---|---|---|---|---|"]
    for n, rs in reqs.items():
        def s(sel):
            t = [r["ttft"] for r in rs if sel(r)]
            return f"{len(t)} / {np.mean(t):.0f} / {pct(t, 90):.0f}" if t else "0"
        cf = lambda sub: np.nanmean([r["cached"] / r["isl"] for r in rs if r["subagent"] == sub and r["cached"] is not None and r["isl"]])
        md.append(f"| {n} | {s(lambda r: not r['subagent'])} | {s(lambda r: r['subagent'])} | {s(lambda r: r['turn'] == 0)} | {cf(False):.3f} / {cf(True):.3f} |")

    # 5. Realized cache reuse and where the time goes.
    md += ["\n## 5. Realized reuse and the slowest 1% of requests\n",
           "| run | requests | server cached fraction (token-weighted) | uncached tokens / request | p99 TTFT ms | p99 requests: mean uncached k / mean input k / sub-agent share / mean gap s |",
           "|---|---|---|---|---|---|"]
    for n, rs in reqs.items():
        ok = [r for r in rs if r["cached"] is not None]
        frac = sum(r["cached"] for r in ok) / max(sum(r["isl"] for r in ok), 1)
        p99 = pct([r["ttft"] for r in rs], 99)
        tail = [r for r in ok if r["ttft"] >= p99]
        gaps = [r["gap_s"] for r in tail if r["gap_s"] is not None]
        md.append(f"| {n} | {len(rs)} | {frac:.3f} | {np.mean([r['uncached'] for r in ok]) / 1e3:.1f}k | {p99:.0f} | "
                  f"{np.mean([r['uncached'] for r in tail]) / 1e3:.1f} / {np.mean([r['isl'] for r in tail]) / 1e3:.0f} / "
                  f"{np.mean([r['subagent'] for r in tail]):.2f} / {np.mean(gaps) if gaps else float('nan'):.0f} |")

    # 6. Server-side view: where TTFT goes, routing quality, pool balance, frontend CPU.
    def hist(m, name, stat, label_filter=None):
        rows = [r for r in m.get(name, []) if not label_filter or all(r["labels"].get(k) == v for k, v in label_filter.items())]
        if not rows:
            return float("nan")
        if stat == "count":
            return sum(r["stats"].get("count", 0) for r in rows)
        if stat == "sum":
            return sum(r["stats"].get("sum", 0) for r in rows)
        # Weighted by count across series.
        c = np.array([r["stats"].get("count", 0) for r in rows], float)
        v = np.array([r["stats"].get(stat, np.nan) for r in rows], float)
        return float(np.nansum(c * v) / c.sum()) if c.sum() else float("nan")

    def gauge_spread(m, name, worker_type=None):
        rows = [r for r in m.get(name, []) if worker_type is None or r["labels"].get("worker_type") == worker_type]
        avgs = np.array([r["stats"].get("avg", np.nan) for r in rows], float)
        avgs = avgs[np.isfinite(avgs)]
        if not len(avgs):
            return "–"
        return f"{avgs.mean():.0f} (max/mean {avgs.max() / max(avgs.mean(), 1e-9):.2f}, CV {avgs.std() / max(avgs.mean(), 1e-9):.2f})"

    stages = sorted({r["labels"].get("stage", "") for m in mets.values() for r in m.get("dynamo_frontend_stage_duration_seconds", [])})
    rows_spec = [
        ("frontend TTFT mean / p90 ms", lambda m: f"{hist(m, 'dynamo_frontend_time_to_first_token_seconds', 'avg') * 1e3:.0f} / {hist(m, 'dynamo_frontend_time_to_first_token_seconds', 'p90_estimate') * 1e3:.0f}"),
        ("router-observed TTFT mean / p90 ms (after tokenization)", lambda m: f"{hist(m, 'dynamo_component_router_time_to_first_token_seconds', 'avg') * 1e3:.0f} / {hist(m, 'dynamo_component_router_time_to_first_token_seconds', 'p90_estimate') * 1e3:.0f}"),
        ("tokenize mean / p90 / p99 ms", lambda m: f"{hist(m, 'dynamo_frontend_tokenize_seconds', 'avg') * 1e3:.0f} / {hist(m, 'dynamo_frontend_tokenize_seconds', 'p90_estimate') * 1e3:.0f} / {hist(m, 'dynamo_frontend_tokenize_seconds', 'p99_estimate') * 1e3:.0f}"),
        *[(f"stage `{st}` mean ms", (lambda st: lambda m: f"{hist(m, 'dynamo_frontend_stage_duration_seconds', 'avg', {'stage': st}) * 1e3:.1f}")(st)) for st in stages if st],
        ("router KV hit rate mean / p10", lambda m: f"{hist(m, 'dynamo_component_router_kv_hit_rate', 'avg'):.3f} / {hist(m, 'dynamo_component_router_kv_hit_rate', 'p10_estimate'):.3f}"),
        ("overlap-lost events / blocks lost", lambda m: f"{hist(m, 'dynamo_component_router_overlap_blocks_lost', 'count'):.0f} / {hist(m, 'dynamo_component_router_overlap_blocks_lost', 'sum'):.0f}"),
        ("prefill worker active prefill tokens", lambda m: gauge_spread(m, "dynamo_frontend_worker_active_prefill_tokens", "prefill")),
        ("prefill worker active requests", lambda m: gauge_spread(m, "dynamo_frontend_worker_active_requests", "prefill")),
        ("decode worker active decode blocks", lambda m: gauge_spread(m, "dynamo_frontend_worker_active_decode_blocks", "decode")),
        ("decode worker active requests", lambda m: gauge_spread(m, "dynamo_frontend_worker_active_requests", "decode")),
        ("frontend tokio worker busy ratio (mean of 48)", lambda m: f"{np.nanmean([r['stats'].get('avg', np.nan) for r in m.get('dynamo_tokio_worker_busy_ratio', [])]):.2f}"),
    ]
    md += ["\n## 6. Server-side view (Prometheus export)\n",
           "Per-worker gauges: mean over workers of the time-averaged value; max/mean and CV across workers measure imbalance.\n",
           "| metric | " + " | ".join(mets) + " |", "|" + "---|" * (len(mets) + 1)]
    for label, fn in rows_spec:
        cells = []
        for n, m in mets.items():
            try:
                cells.append(fn(m) if m else "–")
            except Exception as e:  # a metric missing from one run
                cells.append(f"n/a ({type(e).__name__})")
        md.append(f"| {label} | " + " | ".join(cells) + " |")

    (root / "STUDY.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
