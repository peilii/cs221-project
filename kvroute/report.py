"""Tables, plots, and decision explanations for a kvroute run directory."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from kvroute import FEATURE_NAMES
from kvroute.mlp import predict

COLUMNS = [
    ("mean_ttft_ms", "mean TTFT ms", "{:.0f}"),
    ("p50_ttft_ms", "p50", "{:.0f}"),
    ("p90_ttft_ms", "p90", "{:.0f}"),
    ("p99_ttft_ms", "p99", "{:.0f}"),
    ("total_tok_s", "total tok/s", "{:.0f}"),
    ("prefix_reuse", "prefix reuse", "{:.3f}"),
    ("max_worker_share", "max worker share", "{:.3f}"),
    ("worker_share_cv", "share CV", "{:.2f}"),
]


def markdown_table(results: list[dict], reference: str = "kv_default") -> str:
    ref = {r["speed"]: r["metrics"] for r in results if r["policy"] == reference}
    head = "| speed | policy | " + " | ".join(c[1] for c in COLUMNS) + f" | mean TTFT vs {reference} |"
    lines = [head, "|" + "---|" * (len(COLUMNS) + 3)]
    for r in sorted(results, key=lambda r: (r["speed"], r["metrics"]["mean_ttft_ms"])):
        m = r["metrics"]
        cells = [fmt.format(m[k]) for k, _, fmt in COLUMNS]
        base = ref.get(r["speed"], {}).get("mean_ttft_ms")
        delta = f"{(m['mean_ttft_ms'] / base - 1) * 100:+.1f}%" if base else "n/a"
        lines.append(f"| {r['speed']:g}x | {r['policy']} | " + " | ".join(cells) + f" | {delta} |")
    return "\n".join(lines)


def plot_results(results: list[dict], out: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    paths = []
    for speed in sorted({r["speed"] for r in results}):
        rows = sorted(
            (r for r in results if r["speed"] == speed), key=lambda r: r["metrics"]["mean_ttft_ms"]
        )
        names = [r["policy"] for r in rows]
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
        y = np.arange(len(rows))
        for ax, key, title in (
            (axes[0], "mean_ttft_ms", "Mean TTFT (ms)"),
            (axes[1], "p90_ttft_ms", "p90 TTFT (ms)"),
        ):
            ax.barh(y, [r["metrics"][key] for r in rows], color="#4C72B0")
            ax.set_yticks(y, names)
            ax.invert_yaxis()
            ax.set_title(title)
        ax = axes[2]
        for r in rows:
            counts = np.array(r["metrics"]["worker_counts"], dtype=float)
            ax.plot(np.sort(counts / counts.sum())[::-1], marker=".", label=r["policy"])
        ax.axhline(1 / len(counts), color="grey", ls="--", lw=1)
        ax.set_title("Prefill worker request share (sorted)")
        ax.set_xlabel("worker rank")
        ax.legend(fontsize=8)
        fig.suptitle(f"20P/10D mocker, Mooncake tool-agent trace, {speed:g}x arrival rate")
        fig.tight_layout()
        path = out / f"compare_{speed:g}x.png"
        fig.savefig(path, dpi=130)
        plt.close(fig)
        paths.append(path)
    return paths


def plot_training(history: dict, out: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.plot(history["train_mse"], label="train")
    ax.plot(history["val_mse"], label="validation")
    ax.set_xlabel("epoch")
    ax.set_ylabel("MSE on log TTFT")
    ax.set_title(f"TTFT model fit (val R² = {history['val_r2']:.2f})")
    ax.legend()
    fig.tight_layout()
    path = out / "training_curve.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def permutation_importance(params: dict, x: np.ndarray, y: np.ndarray, seed: int = 0) -> dict:
    """Increase in MSE when one feature column is shuffled: how much the model relies on it."""
    rng = np.random.default_rng(seed)
    base = float(np.mean((predict(params, x) - y) ** 2))
    out = {}
    for j, name in enumerate(FEATURE_NAMES):
        xp = x.copy()
        xp[:, j] = rng.permutation(xp[:, j])
        out[name] = float(np.mean((predict(params, xp) - y) ** 2)) - base
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


def explain_decisions(log_path: Path, k: int = 3, top: int = 3) -> str:
    """Render a few logged decisions: the chosen worker and the runners-up with their features."""
    picks = []
    with open(log_path) as f:
        for line in f:
            d = json.loads(line)
            if not d["explore"] and len(d["costs"]) > 1:
                picks.append(d)
    if not picks:
        return "(no decisions logged)"
    # Prefer decisions where cache and load disagree: the chosen worker is not the best-cached one.
    gap = FEATURE_NAMES.index("cache_gap_k")
    tradeoffs = [d for d in picks if d["features"][d["chosen"]][gap] > 0]
    sample = (tradeoffs or picks)[:: max(1, len(tradeoffs or picks) // k)][:k]
    cols = ["cached_k", "uncached_k", "prefill_load_k", "active_requests"]
    out = []
    for d in sample:
        order = np.argsort(d["costs"])[:top]
        out.append(f"request `{d['rid']}` (ISL {d['features'][0][0]:.1f}k tokens)\n")
        out.append("| rank | worker | predicted log TTFT | " + " | ".join(cols) + " |")
        out.append("|" + "---|" * (len(cols) + 3))
        for rank, row in enumerate(order):
            f = d["features"][row]
            mark = " (chosen)" if row == d["chosen"] else ""
            vals = " | ".join(f"{f[FEATURE_NAMES.index(c)]:.2f}" for c in cols)
            out.append(f"| {rank + 1} | {d['workers'][row]}{mark} | {d['costs'][row]:.3f} | {vals} |")
        best_cache = max(range(len(d["costs"])), key=lambda r: d["features"][r][FEATURE_NAMES.index("cached_k")])
        f = d["features"][best_cache]
        out.append(
            f"\nBest-cached worker {d['workers'][best_cache]}: cached {f[1]:.2f}k, "
            f"queued prefill {f[5]:.2f}k, predicted {d['costs'][best_cache]:.3f}.\n"
        )
    return "\n".join(out)
