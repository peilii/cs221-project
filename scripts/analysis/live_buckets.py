import json, sys
B = [(0, 2e3), (2e3, 8e3), (8e3, 16e3), (16e3, 32e3), (32e3, 64e3), (64e3, 1e9)]
def pct(a, q):
    a = sorted(a); return a[min(len(a) - 1, int(q / 100 * len(a)))] if a else float("nan")
for run in sys.argv[1:]:
    rows = []
    for line in open(f"{run}/aiperf/profile_export.jsonl"):
        d = json.loads(line); m = d["metrics"]
        if d["metadata"].get("benchmark_phase") != "profiling" or "time_to_first_token" not in m: continue
        p = m.get("usage_prompt_tokens", {}).get("value"); c = m.get("usage_prompt_cache_read_tokens", {}).get("value", 0) or 0
        if p is None: continue
        rows.append((p - c, m["time_to_first_token"]["value"]))
    allt = [t for _, t in rows]
    print(f"== {run}: n={len(rows)} mean {sum(allt)/len(allt):.0f} p90 {pct(allt,90):.0f} p99 {pct(allt,99):.0f}")
    for lo, hi in B:
        t = [x for u, x in rows if lo <= u < hi]
        if t: print(f"   unc {lo/1e3:>3.0f}-{hi/1e3:<5.0f}k n={len(t):5d} share {len(t)/len(rows)*100:5.1f}% mean {sum(t)/len(t):6.0f} p50 {pct(t,50):6.0f} p99 {pct(t,99):6.0f}")
