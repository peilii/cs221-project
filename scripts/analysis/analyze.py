import json, sys
from pathlib import Path
import numpy as np
D = Path(sys.argv[1]); seeds = [int(s) for s in sys.argv[2].split(",")]
BUCKETS = [(0, 2e3), (2e3, 8e3), (8e3, 16e3), (16e3, 32e3), (32e3, 64e3), (64e3, 1e9)]
def load(name, s):
    R = json.loads((D / f"{name}_s{s}.json").read_text())
    t0 = min(r["arrival_ms"] for r in R)
    for r in R:
        r["t"] = (r["arrival_ms"] - t0) / 1e3
        r["unc"] = r["input_length"] - (r["reused_input_tokens"] or 0)
        r["qw"] = r.get("queue_wait_ms") or 0.0
    return [r for r in R if r["ttft_ms"] is not None]
for name in ("kv_default", "best"):
    rows = {b: [] for b in BUCKETS}; warm_q = []; steady_q = []
    for s in seeds:
        R = load(name, s)
        warm = [r for r in R if r["t"] < 300]; st = [r for r in R if r["t"] >= 300]
        warm_q.append((np.mean([r["qw"] > 0 for r in warm]), np.mean([r["qw"] for r in warm])))
        steady_q.append((np.mean([r["qw"] > 0 for r in st]), np.mean([r["qw"] for r in st])))
        for r in st:
            for b in BUCKETS:
                if b[0] <= r["unc"] < b[1]:
                    rows[b].append((r["ttft_ms"], r["qw"]))
    print(f"== {name}: warmup queued {np.mean([q[0] for q in warm_q])*100:.1f}% mean wait {np.mean([q[1] for q in warm_q]):.1f} ms | steady queued {np.mean([q[0] for q in steady_q])*100:.2f}% mean wait {np.mean([q[1] for q in steady_q]):.2f} ms")
    allt = np.array([x[0] for b in BUCKETS for x in rows[b]])
    print(f"   steady n={len(allt)} mean {allt.mean():.0f} p90 {np.percentile(allt,90):.0f} p99 {np.percentile(allt,99):.0f}")
    for b in BUCKETS:
        a = np.array(rows[b]);
        if len(a)==0: continue
        print(f"   uncached {b[0]/1e3:>4.0f}-{b[1]/1e3:<5.0f}k n={len(a):5d} share {len(a)/len(allt)*100:5.1f}% ttft mean {a[:,0].mean():7.0f} p99 {np.percentile(a[:,0],99):7.0f}  queued {np.mean(a[:,1]>0)*100:5.2f}% wait mean {a[:,1].mean():6.1f}")
