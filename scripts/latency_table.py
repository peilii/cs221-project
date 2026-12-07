"""Re-evaluate frozen policies on the held-out synthetic conditions and report throughput and
p50 / mean / p90 / p99 TTFT relative to kv_default.

    python scripts/latency_table.py OUT_DIR [name=model.json ...] [--topologies 20x10,10x10,24x6]

With model arguments, those models are scored instead of the default set (baselines are always
included). Writes test_results.json in the format scripts/select_round.py reads.
"""

import json
import sys
from pathlib import Path

import numpy as np

from kvroute import sim
from kvroute.search import Evaluator, make_conditions, tlabel

R = Path(__file__).resolve().parents[1] / "results"


def main() -> None:
    args = sys.argv[1:]
    topo_arg = "20x10,10x10,24x6"
    if "--topologies" in args:
        i = args.index("--topologies")
        topo_arg = args[i + 1]
        del args[i : i + 2]
    out = Path(args[0])
    out.mkdir(parents=True, exist_ok=True)
    test = R / "throughput_v4_w0.1" / "test_trace.jsonl"
    pairs = [tuple(int(x) for x in t.split("x")) for t in topo_arg.split(",")]
    topos = [(p, d, kv) for p, d in pairs for kv in (1_000_000, 16_000_000)]
    conds = make_conditions(test, topos, [128, 256, 384, 512, 768], [], 768)
    load = lambda name: json.loads((R / name / "cem_model.json").read_text())
    policies = [
        sim.BASELINES["kv_default"],
        sim.BASELINES["two_tier"],
        sim.Policy("tuned_default", selection={"type": "dynamo-default-cost-fn",
                                               "parameters": {"overlap_score_credit": 4.0, "prefill_load_scale": 2.0}}),
    ]
    if len(args) > 1:
        for spec in args[1:]:
            name, path = spec.split("=", 1)
            policies.append(sim.learned(name, json.loads(Path(path).read_text())))
    else:
        policies += [sim.learned("previous", load("throughput_synthetic_v2")),
                     sim.learned("throughput_only", load("throughput_v3")),
                     sim.learned("balanced", load("throughput_v4_w0.1"))]
    ev = Evaluator(6, out)
    rows = ev.run(policies, conds)
    ev.pool.shutdown()
    res = {p.name: r for p, r in zip(policies, rows)}
    (out / "results.json").write_text(json.dumps({"conditions": conds, "results": res}, indent=1))
    (out / "test_results.json").write_text(json.dumps({"conditions": conds, "results": res}, indent=1))
    base = res["kv_default"]
    metrics = [("steady_tok_s", "throughput"), ("p50_ttft_ms", "p50 TTFT"), ("mean_ttft_ms", "mean TTFT"),
               ("p90_ttft_ms", "p90 TTFT"), ("p99_ttft_ms", "p99 TTFT")]
    md = ["# Throughput and TTFT percentiles, held-out synthetic half\n",
          "Mean change vs kv_default over 5 loads (128–768 in flight). Throughput: higher is better; TTFT: lower is better.\n"]
    for key, label in metrics:
        md += [f"\n## {label}\n", "| topology | " + " | ".join(res) + " |", "|" + "---|" * (len(res) + 1)]
        for topo in dict.fromkeys(c[2:] for c in conds):
            idx = [i for i, c in enumerate(conds) if c[2:] == topo]
            md.append(f"| {tlabel(topo)} | " + " | ".join(
                f"{np.mean([res[n][i][key] / base[i][key] - 1 for i in idx]) * 100:+.1f}%" for n in res) + " |")
    first = topos[0][:2]
    md += [f"\n## p50 TTFT by load, {first[0]}P/{first[1]}D (ms)\n", "| policy | " + " | ".join(f"c={c[1]}" for c in conds if c[2:] == (*first, 1_000_000)) + " |",
           "|" + "---|" * 6]
    for kv in (1_000_000, 16_000_000):
        idx = [i for i, c in enumerate(conds) if c[2:] == (*first, kv)]
        for n in res:
            md.append(f"| {n}, {kv // 10**6}M KV | " + " | ".join(f"{res[n][i]['p50_ttft_ms']:.0f}" for i in idx) + " |")
    (out / "LATENCY.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
