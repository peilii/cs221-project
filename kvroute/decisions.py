"""Print each routing decision and why the policy made it.

    python -m kvroute.decisions --log results/explain_throughput_v4_w0.1/decisions.jsonl \
        --model results/throughput_v4_w0.1/cem_model.json --limit 10 [--only-tradeoffs] [--rid ID]

The log comes from the cs221-learned-cost plugin's `log_path` (simulator or live frontend): one
line per decision with every candidate's features and score. For each request this prints the
chosen worker, the runner-up and the best-cached worker, then explains the choice against the
runner-up with two counterfactuals: give the chosen worker the runner-up's cache features (how
much its cache advantage was worth) and, separately, the runner-up's load features (how much its
load difference was worth). It also says whether Dynamo's default cost (uncached + queued tokens,
1:1) would have picked the same worker.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from kvroute import FEATURE_NAMES, mlp

F = {n: i for i, n in enumerate(FEATURE_NAMES)}
CACHE = [F[n] for n in ("cached_k", "uncached_k", "hit_ratio", "cache_gap_k")]
LOAD = [F[n] for n in ("prefill_load_k", "rel_prefill_load_k", "active_requests")] + (
    [F["rel_active_requests"]] if "rel_active_requests" in F else [])


def _cost(params: dict, x: np.ndarray) -> float:
    return float(mlp.predict(params, x[None, :])[0])


def explain(d: dict, params: dict) -> str:
    X = np.array(d["features"], dtype=float)
    n_feat = X.shape[1]
    costs = np.array(d["costs"], dtype=float)
    workers = d["workers"]
    ch = d["chosen"]
    order = np.argsort(costs)
    runner = next((int(r) for r in order if r != ch), None)
    cached = X[:, F["cached_k"]]
    # A best-cached worker only exists when someone holds strictly more cache than the chosen one.
    best_cache = int(np.argmax(cached)) if cached.max() > cached[ch] + 1e-9 else None
    default = int(np.argmin(X[:, F["uncached_k"]] + X[:, F["prefill_load_k"]]))
    isl = X[ch, F["isl_k"]]

    def row(tag: str, r: int) -> str:
        x = X[r]
        return (f"  {tag:<11} worker {workers[r]:>3}: cached {x[F['cached_k']]:6.1f}k ({x[F['hit_ratio']] * 100:3.0f}%)"
                f"  queued prefill {x[F['prefill_load_k']]:6.1f}k  active {x[F['active_requests']]:3.0f}"
                f"  score {costs[r]:.3f}")

    lines = [f"request {d['rid']}  input {isl:.1f}k tokens  -> worker {workers[ch]}"
             + ("  (random exploration)" if d.get("explore") else "")]
    lines.append(row("chosen", ch))
    if runner is not None:
        lines.append(row("runner-up", runner))
    if best_cache is not None and best_cache != runner:
        lines.append(row("best-cached", best_cache))
    if default not in (ch, runner, best_cache):
        lines.append(row("default's", default))

    if runner is not None and not d.get("explore"):
        base = _cost(params, X[ch])
        swap_cache = X[ch].copy()
        swap_cache[[i for i in CACHE if i < n_feat]] = X[runner][[i for i in CACHE if i < n_feat]]
        swap_load = X[ch].copy()
        swap_load[[i for i in LOAD if i < n_feat]] = X[runner][[i for i in LOAD if i < n_feat]]
        cache_effect = _cost(params, swap_cache) - base  # > 0: its cache made the chosen worker cheaper
        load_effect = _cost(params, swap_load) - base     # > 0: its load made the chosen worker cheaper
        dc = X[ch, F["cached_k"]] - X[runner, F["cached_k"]]
        dl = X[ch, F["prefill_load_k"]] - X[runner, F["prefill_load_k"]]
        da = X[ch, F["active_requests"]] - X[runner, F["active_requests"]]
        word = lambda v, more, less: f"{abs(v):.1f}k {more if v > 0 else less}" if abs(v) >= 0.05 else "the same"
        if abs(costs[runner] - costs[ch]) < 1e-9:
            why = "tie with the runner-up; the first candidate in row order was taken"
        else:
            parts = []
            if abs(cache_effect) > 1e-6:
                parts.append(f"it has {word(dc, 'more', 'less')} cached tokens, which the policy scores as "
                             f"{'better' if cache_effect > 0 else 'worse'} by {abs(cache_effect):.3f}")
            if abs(load_effect) > 1e-6:
                act = f"{abs(da):.0f} {'more' if da > 0 else 'fewer'} active requests" if da else "the same active requests"
                parts.append(f"it has {word(dl, 'more', 'fewer')} queued prefill tokens and {act}, which the policy scores as "
                             f"{'better' if load_effect > 0 else 'worse'} by {abs(load_effect):.3f}")
            winner = "cache" if cache_effect >= load_effect else "load"
            why = "; ".join(parts) + f". Deciding factor: {winner}" if parts else "the scores differ only through cluster-wide inputs"
        lines.append(f"  why (vs runner-up): {why}.")
        if best_cache is not None and best_cache != runner:
            bc_dc = X[best_cache, F["cached_k"]] - X[ch, F["cached_k"]]
            bc_dl = X[best_cache, F["prefill_load_k"]] - X[ch, F["prefill_load_k"]]
            lines.append(f"  not the best-cached worker {workers[best_cache]}: {bc_dc:.1f}k more cached tokens but "
                         f"{bc_dl:+.1f}k queued prefill; scored {costs[best_cache] - costs[ch]:+.3f} worse.")
    lines.append(f"  Dynamo default (approximated as uncached + queued tokens, 1:1) would pick worker {workers[default]}"
                 + (" (same)" if default == ch else " (different)"))
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(prog="kvroute.decisions")
    ap.add_argument("--log", required=True, help="decision log from the plugin's log_path")
    ap.add_argument("--model", required=True, help="the policy parameters that produced the log")
    ap.add_argument("--limit", type=int, default=10)
    ap.add_argument("--skip", type=int, default=0, help="skip this many decisions first (e.g. warm-up)")
    ap.add_argument("--only-tradeoffs", action="store_true",
                    help="only decisions where the best-cached and least-loaded workers differ")
    ap.add_argument("--only-different", action="store_true", help="only decisions where Dynamo's default would differ")
    ap.add_argument("--rid", default=None, help="print one request id")
    args = ap.parse_args()

    params = json.loads(Path(args.model).read_text())
    shown = skipped = 0
    with open(args.log) as f:
        for line in f:
            d = json.loads(line)
            if args.rid and d["rid"] != args.rid:
                continue
            X = np.array(d["features"], dtype=float)
            if len(X) < 2:
                continue
            if args.only_tradeoffs:
                c, l = X[:, F["cached_k"]], X[:, F["prefill_load_k"]]
                # Real trade-off: someone has cache, and the best-cached worker is not among the least loaded.
                if c.max() <= 0 or l[int(np.argmax(c))] <= l.min() + 1e-9:
                    continue
            if args.only_different:
                default = int(np.argmin(X[:, F["uncached_k"]] + X[:, F["prefill_load_k"]]))
                if default == d["chosen"]:
                    continue
            if skipped < args.skip:
                skipped += 1
                continue
            print(explain(d, params))
            print()
            shown += 1
            if shown >= args.limit:
                break
    if not shown:
        print("no matching decisions")


if __name__ == "__main__":
    main()
