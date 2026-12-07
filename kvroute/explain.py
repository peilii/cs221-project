"""Explain a learned routing policy in terms an engineer can check.

    python -m kvroute.explain --model results/throughput_synthetic_v2/cem_model.json \
        --trace results/throughput_synthetic_v2/test_trace.jsonl --concurrency 512 --out results/explain_cem

Replays the policy with decision logging, then reports
  * how often it picks the best-cached worker, the least-loaded worker, or the worker Dynamo's
    default additive cost (uncached + queued prefill tokens) would pick;
  * its exchange rate: how many queued prefill tokens it treats as equal to 1k cached tokens
    (Dynamo's default is 1 by construction);
  * what it does when the best-cached worker and the least-loaded worker differ, by load gap;
  * a contour plot of its cost over (cached tokens, queued prefill tokens).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from kvroute import FEATURE_NAMES, mlp, sim

F = {name: i for i, name in enumerate(FEATURE_NAMES)}


def _shift(x: np.ndarray, cached: float = 0.0, load: float = 0.0, active: float = 0.0) -> np.ndarray:
    """Move one candidate's state, keeping the derived features consistent."""
    y = x.copy()
    isl = max(y[F["isl_k"]], 1e-3)
    y[F["cached_k"]] = np.clip(y[F["cached_k"]] + cached, 0, isl)
    y[F["uncached_k"]] = isl - y[F["cached_k"]]
    y[F["hit_ratio"]] = y[F["cached_k"]] / isl
    y[F["cache_gap_k"]] = max(0.0, y[F["cache_gap_k"]] - cached)
    y[F["prefill_load_k"]] = max(0.0, y[F["prefill_load_k"]] + load)
    y[F["rel_prefill_load_k"]] = max(0.0, y[F["rel_prefill_load_k"]] + load)
    y[F["active_requests"]] = max(0.0, y[F["active_requests"]] + active)
    return y


def exchange_rates(params: dict, states: np.ndarray) -> dict:
    """Local trade-offs of the cost at real candidate states, in k queued prefill tokens."""
    base = mlp.predict(params, states)
    d_load = mlp.predict(params, np.array([_shift(s, load=1.0) for s in states])) - base
    d_cache = mlp.predict(params, np.array([_shift(s, cached=1.0) for s in states])) - base
    d_active = mlp.predict(params, np.array([_shift(s, active=1.0) for s in states])) - base
    ok = d_load > 1e-9
    return {
        "load_increases_cost": float(np.mean(d_load > 0)),
        "cache_decreases_cost": float(np.mean(d_cache < 0)),
        # 1k more cached tokens is worth this many k queued prefill tokens.
        "cache_k_per_load_k": np.percentile(-d_cache[ok] / d_load[ok], [25, 50, 75]).tolist(),
        "active_request_in_load_k": np.percentile(d_active[ok] / d_load[ok], [25, 50, 75]).tolist(),
    }


def decision_stats(decisions: list[dict]) -> tuple[dict, list[dict]]:
    agree = {"best_cached": 0, "least_loaded": 0, "dynamo_default_cost": 0}
    conflicts = []
    n = 0
    for d in decisions:
        X = np.array(d["features"])
        if d["explore"] or len(X) < 2:
            continue
        n += 1
        c, load = X[:, F["cached_k"]], X[:, F["prefill_load_k"]]
        default = X[:, F["uncached_k"]] + load
        ch = d["chosen"]
        best_c, least_l = c.max(), load.min()
        agree["best_cached"] += c[ch] >= best_c - 1e-9
        agree["least_loaded"] += load[ch] <= least_l + 1e-9
        agree["dynamo_default_cost"] += default[ch] <= default.min() + 1e-9
        bc = np.flatnonzero(c >= best_c - 1e-9)
        ll = np.flatnonzero(load <= least_l + 1e-9)
        if not set(bc) & set(ll) and best_c > 0:
            # Cheapest best-cached worker vs the least-loaded worker with the most cache.
            b = bc[np.argmin(load[bc])]
            l = ll[np.argmax(c[ll])]
            conflicts.append({
                "load_gap_k": float(load[b] - load[l]),
                "cache_gain_k": float(c[b] - c[l]),
                "chose": "best_cached" if c[ch] >= best_c - 1e-9 else "least_loaded" if load[ch] <= least_l + 1e-9 else "other",
            })
    return {k: v / max(n, 1) for k, v in agree.items()} | {"decisions": n}, conflicts


def conflict_table(conflicts: list[dict]) -> list[str]:
    lines = ["| load gap (k tokens) of best-cached worker | decisions | chose best-cached | chose least-loaded | other | median cache gain (k) |",
             "|---|---|---|---|---|---|"]
    edges = [0, 2, 5, 10, 20, 40, 80, np.inf]
    for lo, hi in zip(edges[:-1], edges[1:]):
        rows = [c for c in conflicts if lo <= c["load_gap_k"] < hi]
        if not rows:
            continue
        frac = {k: sum(r["chose"] == k for r in rows) / len(rows) for k in ("best_cached", "least_loaded", "other")}
        gain = np.median([r["cache_gain_k"] for r in rows])
        label = f"{lo:g}–{hi:g}" if np.isfinite(hi) else f"≥{lo:g}"
        lines.append(f"| {label} | {len(rows)} | {frac['best_cached']:.0%} | {frac['least_loaded']:.0%} | {frac['other']:.0%} | {gain:.1f} |")
    return lines


def contour(params: dict, states: np.ndarray, out: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    med = np.median(states, axis=0)
    isl = med[F["isl_k"]]
    cached = np.linspace(0, isl, 60)
    load = np.linspace(0, np.percentile(states[:, F["prefill_load_k"]], 95), 60)
    grid = []
    for l in load:
        for c in cached:
            x = med.copy()
            x[F["cached_k"]] = c
            x[F["uncached_k"]] = isl - c
            x[F["hit_ratio"]] = c / isl
            x[F["cache_gap_k"]] = isl - c  # gap to a fully cached peer
            x[F["prefill_load_k"]] = l
            x[F["rel_prefill_load_k"]] = l
            grid.append(x)
    z = mlp.predict(params, np.array(grid)).reshape(len(load), len(cached))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    cs = axes[0].contourf(cached, load, z, levels=20, cmap="viridis")
    fig.colorbar(cs, ax=axes[0], label="learned cost (lower = preferred)")
    axes[0].set_title(f"Learned policy (request of {isl:.1f}k tokens)")
    zd = (isl - cached)[None, :] + load[:, None]
    cs2 = axes[1].contourf(cached, load, zd, levels=20, cmap="viridis")
    fig.colorbar(cs2, ax=axes[1], label="uncached + queued (k tokens)")
    axes[1].set_title("Dynamo default additive cost")
    for ax in axes:
        ax.set_xlabel("cached prefix on worker (k tokens)")
        ax.set_ylabel("queued prefill on worker (k tokens)")
    fig.suptitle("Iso-cost lines: workers on the same line look equally good")
    fig.tight_layout()
    path = out / "cost_contour.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def main() -> None:
    ap = argparse.ArgumentParser(prog="kvroute.explain")
    ap.add_argument("--model", required=True)
    ap.add_argument("--trace", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prefill", type=int, default=20)
    ap.add_argument("--decode", type=int, default=10)
    ap.add_argument("--concurrency", type=int, default=512)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    params = json.loads(Path(args.model).read_text())
    res = sim.run_logged(args.trace, params, out / "decisions.jsonl", name="explain",
                         topology=sim.Topology(args.prefill, args.decode),
                         concurrency=args.concurrency, workdir=out / "work")
    decisions = [json.loads(l) for l in open(res["log_path"])]
    states = np.array([f for d in decisions for f in d["features"]])
    rates = exchange_rates(params, states)
    agree, conflicts = decision_stats(decisions)
    plot = contour(params, states, out)

    q = rates["cache_k_per_load_k"]
    a = rates["active_request_in_load_k"]
    md = [
        f"# What the learned policy does\n",
        f"Model `{args.model}`, {args.prefill}P/{args.decode}D, {args.concurrency} in flight, trace `{Path(args.trace).name}`; "
        f"{agree['decisions']} routing decisions.\n",
        "## Agreement with simple rules\n",
        "| rule | share of decisions where the learned policy picks the same worker |",
        "|---|---|",
        f"| most cached prefix | {agree['best_cached']:.0%} |",
        f"| least queued prefill | {agree['least_loaded']:.0%} |",
        f"| Dynamo default cost (uncached + queued) | {agree['dynamo_default_cost']:.0%} |",
        "\n## Exchange rate (local slopes of the learned cost at real candidate states)\n",
        f"- 1k more cached tokens is worth **{q[1]:.2f}k** queued prefill tokens (interquartile {q[0]:.2f}–{q[2]:.2f}). Dynamo's default: 1.00.",
        f"- One more active request costs as much as {a[1]:.2f}k queued prefill tokens (interquartile {a[0]:.2f}–{a[2]:.2f}).",
        f"- More queued prefill raises the cost in {rates['load_increases_cost']:.0%} of states; more cached prefix lowers it in {rates['cache_decreases_cost']:.0%}.",
        "\n## When the best-cached worker is not the least-loaded one\n",
        f"{len(conflicts)} decisions had that conflict.\n",
        *conflict_table(conflicts),
        f"\n![cost contour]({plot.name})",
    ]
    (out / "EXPLAIN.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
