import json, sys, csv
def pct(a, q):
    a = sorted(a); return a[min(len(a) - 1, int(q / 100 * len(a)))]
rows = {}
for run in sys.argv[1:]:
    t, s0, s1 = [], [], []
    for line in open(f"{run}/aiperf/profile_export.jsonl"):
        d = json.loads(line); m = d["metrics"]; md = d["metadata"]
        if md.get("benchmark_phase") != "profiling" or "time_to_first_token" not in m or md.get("was_cancelled"): continue
        t.append(m["time_to_first_token"]["value"]); s0.append(md["request_start_ns"]); s1.append(md["request_end_ns"])
    dur = (max(s1) - min(s0)) / 1e9
    q = None
    try:
        for r in csv.reader(open(f"{run}/aiperf/server_metrics_export.csv")):
            if len(r) > 7 and r[2] == "dynamo_frontend_router_queue_pending_requests":
                q = max(q or 0.0, float(r[6]))
    except Exception:
        pass
    rows[run] = dict(n=len(t), req_s=len(t) / dur, mean=sum(t) / len(t), p50=pct(t, 50), p90=pct(t, 90), p99=pct(t, 99), qmax=q)
    r = rows[run]
    print(f"{run:18s} n={r['n']:5d} req/s {r['req_s']:6.2f} TTFT mean {r['mean']:6.0f} p50 {r['p50']:5.0f} p90 {r['p90']:6.0f} p99 {r['p99']:6.0f} router-queue max {r['qmax']}")
base = {k: (rows["def_a1_c512"][k] + rows["def_a2_c512"][k]) / 2 for k in ("req_s", "mean", "p50", "p90", "p99")}
print("default mean: " + " ".join(f"{k} {v:.1f}" for k, v in base.items()))
print("A/A spread: " + " ".join(f"{k} ±{abs(rows['def_a1_c512'][k] - rows['def_a2_c512'][k]) / 2 / base[k] * 100:.1f}%" for k in base))
for run in rows:
    if run.startswith("def"): continue
    print(f"{run:18s} " + " ".join(f"{k} {(rows[run][k] / base[k] - 1) * 100:+.1f}%" for k in base))
