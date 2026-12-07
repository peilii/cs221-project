"""Score every policy of one or more search runs on their evaluation (validation) slice.

    python scripts/select_round.py results/loop/r1_A results/loop/r1_B ...

Selection score per condition: steady tok/s / kv_default
  - 0.1 x max(0, p50 TTFT / kv_default - 1) - 0.1 x max(0, p90 TTFT / kv_default - 1),
averaged over conditions. Throughput dominates; TTFT regressions are charged, improvements are not.
Appends to results/loop/LEADERBOARD.md.
"""

import json
import sys
from pathlib import Path

import numpy as np

W = 0.1


def score(rows, base):
    s, t, p50, p90 = [], [], [], []
    for r, b in zip(rows, base):
        tr = r["steady_tok_s"] / b["steady_tok_s"]
        a = r["p50_ttft_ms"] / b["p50_ttft_ms"] - 1
        c = r["p90_ttft_ms"] / b["p90_ttft_ms"] - 1
        s.append(tr - W * max(0, a) - W * max(0, c))
        t.append(tr - 1); p50.append(a); p90.append(c)
    return np.mean(s), np.mean(t), np.mean(p50), np.mean(p90), np.min(t)


def main() -> None:
    lines = []
    for run in map(Path, sys.argv[1:]):
        d = json.loads((run / "test_results.json").read_text())
        res = d["results"]
        base = res["kv_default"]
        for name, rows in res.items():
            if "p50_ttft_ms" not in rows[0]:
                continue
            sc, t, a, c, tmin = score(rows, base)
            lines.append((sc, f"| {run.name} | {name} | {sc:.4f} | {t * 100:+.1f}% | {tmin * 100:+.1f}% | {a * 100:+.1f}% | {c * 100:+.1f}% |"))
    lines.sort(key=lambda x: -x[0])
    head = ["| run | policy | selection score | throughput vs kv_default (mean) | (worst condition) | p50 TTFT | p90 TTFT |",
            "|---|---|---|---|---|---|---|"]
    out = "\n".join(head + [l for _, l in lines])
    print(out)
    board = Path(sys.argv[1]).parent / "LEADERBOARD.md"
    with open(board, "a") as f:
        f.write(f"\n## {', '.join(Path(a).name for a in sys.argv[1:])}\n\n{out}\n")


if __name__ == "__main__":
    main()
