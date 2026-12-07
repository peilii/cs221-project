import json, sys
from pathlib import Path
import numpy as np
D = Path(sys.argv[1]); seeds = [int(s) for s in sys.argv[2].split(",")]
for name in ("kv_default", "best"):
    tot = {"n": 0, "regret_pos": 0, "regret_tok": 0, "unc_tok": 0, "first": 0, "prev_same_w": 0, "prev_other_w": 0}
    for s in seeds:
        R = sorted([r for r in json.loads((D / f"{name}_s{s}.json").read_text()) if r["ttft_ms"] is not None], key=lambda r: r["arrival_ms"])
        t0 = R[0]["arrival_ms"]; last_w = {}
        for r in R:
            unc = r["input_length"] - (r["reused_input_tokens"] or 0)
            prev = last_w.get(r["session"])
            if r["arrival_ms"] - t0 >= 300e3 and unc >= 64e3:
                tot["n"] += 1; tot["unc_tok"] += unc
                g = r["regret_tokens"] or 0
                tot["regret_pos"] += g > 0; tot["regret_tok"] += g
                if prev is None: tot["first"] += 1
                elif prev == r["prefill_worker"]: tot["prev_same_w"] += 1
                else: tot["prev_other_w"] += 1
            last_w[r["session"]] = r["prefill_worker"]
    n = tot["n"]
    print(f"{name:10s} 64k+ uncached n={n}: routed away from a better-cached worker {tot['regret_pos']/n*100:.0f}% "
          f"(regret = {tot['regret_tok']/tot['unc_tok']*100:.1f}% of their uncached tokens); session's previous request on "
          f"same worker {tot['prev_same_w']/n*100:.0f}%, other worker {tot['prev_other_w']/n*100:.0f}%, none seen {tot['first']/n*100:.0f}%")
