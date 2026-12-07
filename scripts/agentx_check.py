"""Evaluate frozen policies on held-out AgentX sessions in the calibrated simulator.

    python scripts/agentx_check.py OUT_DIR [name=model.json ...]

Calibration: 20P/10D, 16M KV tokens per worker, AgentX profile (600 s, 10 s / 300 s idle caps),
seeded snapshot start and agentic warmup. At 256 lanes Dynamo's default reaches 7.1 req/s and
153 ms mean TTFT, close to the live AIPerf run at 256 sessions (7.6 req/s, 222 ms router-side).
"""

import json
import sys
from pathlib import Path

import numpy as np

from kvroute import sim
from kvroute.search import Evaluator

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "data" / "agentx_weka" / "test_sessions.jsonl"
LANES = (256, 512, 1024)


def main() -> None:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    policies = [
        sim.BASELINES["kv_default"],
        sim.BASELINES["two_tier"],
        sim.Policy("tuned_default", selection={"type": "dynamo-default-cost-fn",
                                               "parameters": {"overlap_score_credit": 4.0, "prefill_load_scale": 2.0}}),
    ]
    for spec in sys.argv[2:]:
        name, path = spec.split("=", 1)
        policies.append(sim.learned(name, json.loads(Path(path).read_text())))
    opts = {"trace_format": "weka", "agentic_warmup": True,
            "agentic_profile": {"duration_seconds": 600, "tree_idle_cap_seconds": 300, "global_idle_cap_seconds": 10}}
    conds = [(str(DATA), lanes, 20, 10, 16_000_000) for lanes in LANES]
    ev = Evaluator(6, out, opts)
    rows = ev.run(policies, conds)
    ev.pool.shutdown()
    res = {p.name: r for p, r in zip(policies, rows)}
    (out / "results.json").write_text(json.dumps({"conditions": conds, "results": res}, indent=1))
    base = res["kv_default"]
    md = ["# AgentX, calibrated simulator, held-out sessions (20P/10D, 16M KV)\n",
          "| policy | " + " | ".join(f"{l} lanes: tok/s / p50 / mean / p90 TTFT" for l in LANES) + " |",
          "|" + "---|" * (len(LANES) + 1)]
    for name, r in res.items():
        cells = []
        for x, b in zip(r, base):
            d = lambda k: (x[k] / b[k] - 1) * 100
            cells.append(f"{d('steady_tok_s'):+.1f}% / {d('p50_ttft_ms'):+.1f}% / {d('mean_ttft_ms'):+.1f}% / {d('p90_ttft_ms'):+.1f}%")
        md.append(f"| {name} | " + " | ".join(cells) + " |")
    md += ["", "kv_default absolute: " + "; ".join(
        f"{l} lanes {b['steady_tok_s'] / 1e3:.0f}k tok/s, p50 {b['p50_ttft_ms']:.0f} / mean {b['mean_ttft_ms']:.0f} / p90 {b['p90_ttft_ms']:.0f} ms"
        for l, b in zip(LANES, base))]
    (out / "AGENTX.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
