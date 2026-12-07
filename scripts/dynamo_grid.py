"""Grid over Dynamo's default cost function, scored on both workloads, next to learned models.

    python scripts/dynamo_grid.py OUT_DIR [name=model.json ...]

Workloads (held-out data only): the synthetic trace's second half on 20P/10D, 10P/10D and 24P/6D
with 1M and 16M KV tokens per worker at 128-768 in flight, and the held-out AgentX sessions on
20P/10D, 16M KV at 256 / 512 / 1,024 lanes in the calibrated simulator. Score: per condition,
throughput / kv_default - 0.1 x (p50 regression + p90 regression), averaged within each workload,
then across the two workloads.
"""

import itertools
import json
import sys
from pathlib import Path

import numpy as np

from kvroute import sim
from kvroute.search import Evaluator, make_conditions

ROOT = Path(__file__).resolve().parents[1]
SYN = ROOT / "results" / "throughput_v4_w0.1" / "test_trace.jsonl"
AGX = ROOT.parent / "data" / "agentx_weka" / "test_sessions.jsonl"
CREDITS = (1.0, 2.0, 4.0, 8.0, 16.0)
SCALES = (0.25, 0.5, 1.0, 2.0, 4.0)
W = 0.1


def summarize(rows, base, idx):
    t = [rows[i]["steady_tok_s"] / base[i]["steady_tok_s"] - 1 for i in idx]
    a = [rows[i]["p50_ttft_ms"] / base[i]["p50_ttft_ms"] - 1 for i in idx]
    c = [rows[i]["p90_ttft_ms"] / base[i]["p90_ttft_ms"] - 1 for i in idx]
    score = np.mean([1 + ti - W * max(0, ai) - W * max(0, ci) for ti, ai, ci in zip(t, a, c)])
    return score, np.mean(t), np.mean(a), np.mean(c)


def main() -> None:
    global CREDITS, SCALES
    args = sys.argv[1:]
    for flag in ("--credits", "--scales"):
        if flag in args:
            i = args.index(flag)
            vals = tuple(float(v) for v in args[i + 1].split(","))
            if flag == "--credits":
                CREDITS = vals
            else:
                SCALES = vals
            del args[i : i + 2]
    sys.argv = [sys.argv[0], *args]
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    topos = [(p, d, kv) for p, d in ((20, 10), (10, 10), (24, 6)) for kv in (1_000_000, 16_000_000)]
    syn = make_conditions(SYN, topos, [128, 256, 512, 768], [], 768)
    agx = [(str(AGX), lanes, 20, 10, 16_000_000) for lanes in (256, 512, 1024)]
    conds = syn + agx
    policies = [sim.BASELINES["kv_default"], sim.BASELINES["two_tier"]]
    policies += [
        sim.Policy(f"dynamo_c{c:g}_l{l:g}", selection={"type": "dynamo-default-cost-fn",
                                                     "parameters": {"overlap_score_credit": c, "prefill_load_scale": l}})
        for c, l in itertools.product(CREDITS, SCALES)
    ]
    for spec in sys.argv[2:]:
        name, path = spec.split("=", 1)
        policies.append(sim.learned(name, json.loads(Path(path).read_text())))
    ev = Evaluator(6, out, {"weka_traces": {str(AGX)}})
    rows = ev.run(policies, conds)
    ev.pool.shutdown()
    res = {p.name: r for p, r in zip(policies, rows)}
    (out / "results.json").write_text(json.dumps({"conditions": conds, "results": res}, indent=1))
    base = res["kv_default"]
    si, ai = list(range(len(syn))), list(range(len(syn), len(conds)))
    table = []
    for name, r in res.items():
        s_syn = summarize(r, base, si)
        s_agx = summarize(r, base, ai)
        table.append(((s_syn[0] + s_agx[0]) / 2, name, s_syn, s_agx))
    table.sort(key=lambda x: -x[0])
    md = ["# Dynamo cost-function grid and learned policies on both workloads (held-out data)\n",
          "Score per workload: mean over conditions of throughput / kv_default - 0.1 x (p50 + p90 regressions); overall = mean of the two workloads.\n",
          "| rank | policy | overall | synthetic score | tput | p50 | p90 | AgentX score | tput | p50 | p90 |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, (score, name, s, a) in enumerate(table, 1):
        md.append(f"| {k} | {name} | {score:.4f} | {s[0]:.4f} | {s[1] * 100:+.1f}% | {s[2] * 100:+.1f}% | {s[3] * 100:+.1f}% | "
                  f"{a[0]:.4f} | {a[1] * 100:+.1f}% | {a[2] * 100:+.1f}% | {a[3] * 100:+.1f}% |")
    (out / "GRID.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
