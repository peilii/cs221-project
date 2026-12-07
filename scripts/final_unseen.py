"""Final test on topologies never used for training or selection (12P/12D, 16P/8D), held-out
half of the synthetic trace, load scaled per prefill worker.

    python scripts/final_unseen.py results/loop/final_unseen
"""

import json
import sys
from pathlib import Path

import numpy as np

from kvroute import sim
from kvroute.search import Evaluator, make_conditions, tlabel

R = Path(__file__).resolve().parents[1] / "results"


def dynamo(credit: float, scale: float) -> sim.Policy:
    return sim.Policy(f"dynamo_c{credit:g}_l{scale:g}",
                      selection={"type": "dynamo-default-cost-fn",
                                 "parameters": {"overlap_score_credit": credit, "prefill_load_scale": scale}})


def main() -> None:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    test = R / "throughput_v4_w0.1" / "test_trace.jsonl"
    topos = [(p, d, kv) for p, d in ((12, 12), (16, 8)) for kv in (1_000_000, 16_000_000)]
    conds = make_conditions(test, topos, [], [6.4, 12.8, 25.6, 38.4], 768)
    load = lambda name: json.loads((R / name / "cem_model.json").read_text())
    pols = [sim.BASELINES["kv_default"], sim.BASELINES["two_tier"], dynamo(32, 1), dynamo(128, 1),
            sim.learned("previous_v2", load("throughput_synthetic_v2")),
            sim.learned("balanced_v4", load("throughput_v4_w0.1"))]
    ev = Evaluator(6, out)
    rows = ev.run(pols, conds)
    ev.pool.shutdown()
    res = {p.name: r for p, r in zip(pols, rows)}
    (out / "test_results.json").write_text(json.dumps({"conditions": conds, "results": res}, indent=1))
    base = res["kv_default"]
    md = ["| topology | policy | throughput | p50 TTFT | p90 TTFT |", "|---|---|---|---|---|"]
    for topo in dict.fromkeys(c[2:] for c in conds):
        idx = [i for i, c in enumerate(conds) if c[2:] == topo]
        for n, r in res.items():
            if n == "kv_default":
                continue
            d = lambda k: np.mean([r[i][k] / base[i][k] - 1 for i in idx]) * 100
            md.append(f"| {tlabel(topo)} | {n} | {d('steady_tok_s'):+.1f}% | {d('p50_ttft_ms'):+.1f}% | {d('p90_ttft_ms'):+.1f}% |")
    (out / "UNSEEN.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
