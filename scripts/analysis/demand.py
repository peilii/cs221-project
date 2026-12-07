"""Per-role demand at 20P/10D (default router): how many prefill and decode workers the load needs."""
import json, sys
from pathlib import Path
import numpy as np
D = Path(sys.argv[1]); seeds = [int(s) for s in sys.argv[2].split(",")]; KV = 16e6
def pass_ms(t): return 4.209989e-07 * t * t + 1.518344e-02 * t + 16.50142
def ideal_ms(t, chunk=8192):
    full, rem = divmod(int(t), chunk)
    return full * pass_ms(chunk) + (pass_ms(rem) if rem else 0.0)
for s in seeds:
    R = [r for r in json.loads((D / f"kv_default_s{s}.json").read_text()) if r["ttft_ms"] is not None and r["decode_admit_ms"] is not None and r["done_ms"] is not None]
    t0 = min(r["arrival_ms"] for r in R); lo, hi = t0 + 300e3, max(r["done_ms"] for r in R)
    # Use the window [300 s, last full-lanes point ~ 600 s].
    hi = min(hi, t0 + 600e3); T = (hi - lo) / 1e3
    st = [r for r in R if lo <= r["arrival_ms"] < hi]
    unc = np.array([r["input_length"] - (r["reused_input_tokens"] or 0) for r in st])
    prefill_ws = sum(ideal_ms(u) for u in unc) / 1e3 / T            # busy prefill workers (ideal compute)
    engine_ws = sum(r["prefill_done_ms"] - r["prefill_admit_ms"] for r in st) / 1e3 / T
    # Decode: time-averaged KV held by requests in decode (context = input + output), sampled each second.
    ts = np.arange(lo, hi, 1000.0)
    kv = np.zeros(len(ts)); cnt = np.zeros(len(ts))
    for r in R:
        a, b = r["decode_admit_ms"], r["done_ms"]
        i0, i1 = np.searchsorted(ts, a), np.searchsorted(ts, b)
        kv[i0:i1] += r["input_length"] + r["output_length"]; cnt[i0:i1] += 1
    dec_time = np.array([r["done_ms"] - r["decode_admit_ms"] for r in st])
    print(f"seed {s}: {len(st)/T:.2f} req/s, uncached {unc.mean()/1e3:.1f}k/req, out {np.mean([r['output_length'] for r in st]):.0f} tok/req | "
          f"prefill busy workers: ideal {prefill_ws:.2f}, engine-time {engine_ws:.2f} | decode: in-flight {cnt.mean():.0f} req (p95 {np.percentile(cnt,95):.0f}), "
          f"KV {kv.mean()/1e6:.1f}M tokens = {kv.mean()/KV:.2f} workers (p95 {np.percentile(kv,95)/KV:.2f}), decode time {dec_time.mean()/1e3:.1f} s/req")
