"""Where does a large request's TTFT go? Engine time vs its own ideal prefill, and contention."""
import json, sys
from pathlib import Path
import numpy as np
D = Path(sys.argv[1]); seeds = [int(s) for s in sys.argv[2].split(",")]
def pass_ms(t): return 4.209989e-07 * t * t + 1.518344e-02 * t + 16.50142
def ideal_ms(t, chunk=8192):
    full, rem = divmod(int(t), chunk)
    return full * pass_ms(chunk) + (pass_ms(rem) if rem else 0.0)
for name in ("kv_default", "best"):
    agg = []
    for s in seeds:
        R = [r for r in json.loads((D / f"{name}_s{s}.json").read_text()) if r["ttft_ms"] is not None and r["prefill_admit_ms"] is not None]
        t0 = min(r["arrival_ms"] for r in R)
        byw = {}
        for r in R: byw.setdefault(r["prefill_worker"], []).append(r)
        for r in R:
            if r["arrival_ms"] - t0 < 300e3: continue
            unc = r["input_length"] - (r["reused_input_tokens"] or 0)
            if unc < 32e3: continue
            a, d = r["prefill_admit_ms"], r["prefill_done_ms"]
            # Other prefills on the same worker overlapping this one's engine interval.
            others = [o for o in byw[r["prefill_worker"]] if o is not r and o["prefill_admit_ms"] < d and (o["prefill_done_ms"] or 0) > a]
            inflight_at_admit = sum(1 for o in others if o["prefill_admit_ms"] <= a)
            agg.append((unc, r["ttft_ms"], d - a, ideal_ms(unc), a - r["arrival_ms"], r["ttft_ms"] - (d - r["arrival_ms"]), len(others), inflight_at_admit))
    A = np.array(agg)
    big = A[:, 0] >= 64e3
    for lab, m in (("32-64k", ~big), ("64k+", big)):
        x = A[m]
        print(f"{name:10s} {lab:6s} n={m.sum():4d} ttft {x[:,1].mean():6.0f} | router wait {x[:,4].mean():5.1f} | engine {x[:,2].mean():6.0f} = ideal own {x[:,3].mean():6.0f} + contention {(x[:,2]-x[:,3]).mean():5.0f} | after prefill {x[:,5].mean():5.0f} | overlapping prefills {x[:,6].mean():.1f}, in flight at admit {x[:,7].mean():.2f} ({(x[:,7]>0).mean()*100:.0f}% admitted onto busy worker)")
