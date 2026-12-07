"""Bar charts of the learned routers against Dynamo's default router on the Mooncake trace
(18P/12D): mean, p90 and p99 TTFT and token throughput per worker (input + output tokens/s over the
30 workers) per load, averaged over the five held-out windows.

    python scripts/plot_mc_mlp.py              # MLP router       -> ../final/figures/mc_mlp.png
    python scripts/plot_mc_mlp.py --study mdp  # per-worker MDP vs default + progress -> ../final/figures/mc_mdp.png
    python scripts/plot_mc_mlp.py --study learned  # both          -> ../final/figures/mc_learned.png
    python scripts/plot_mc_mlp.py --study load     # load fix      -> ../final/figures/mc_load.png
    python scripts/plot_mc_mlp.py --study wspt     # WSPT vs MLP   -> ../final/figures/mc_wspt.png
    python scripts/plot_mc_mlp.py --study queue    # + WSPT queue  -> ../final/figures/mc_queue.png

MLP: results/mooncake/toolagent/18p12d/screen/results.json. MDP (state = worker load):
results/mooncake/toolagent/18p12d/mdp/eval/results.json. Change labels (two-series charts only)
are per-window changes vs the first series, averaged over windows, as in results/mooncake/README.md.
"""

import argparse
import json
import statistics as st
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

CODE = Path(__file__).resolve().parents[1]
STUDY = CODE / "results/mooncake/toolagent/18p12d"
LOADS = [16.0, 20.0, 24.0, 27.0, 30.0]
WORKERS = 30  # 18 prefill + 12 decode mocker workers; the replay models workers, not GPUs
SCREEN, MDP = STUDY / "screen/results.json", STUDY / "mdp/eval/results.json"
DEFAULT = (SCREEN, "kv_default", "Default router", "C0")
MLP = (SCREEN, "learned", "MLP router", "C1")
MDPS = [
    (MDP, "mdp_model_based_vi", "Value iteration", "C2"),
    (MDP, "mdp_monte_carlo", "Monte Carlo", "C3"),
    (MDP, "mdp_sarsa", "SARSA", "C4"),
    (MDP, "mdp_q_learning", "Q-learning", "C5"),
]
PROGRESS = (SCREEN, "progress", "Default + progress-aware load", "C8")
MLP_PROGRESS = (SCREEN, "learned_progress", "MLP + progress-aware load", "C9")
WSPT = (SCREEN, "progress_queue_wspt", "Default + progress-aware load + WSPT queue", "C6")
MLP_SYSTEM = (SCREEN, "learned_in_system", "MLP retrained with progress-aware load + WSPT queue", "C7")
# The MDP policies run with progress-aware load, so their reference is the default cost with it too.
STUDIES = {"mlp": [DEFAULT, MLP], "mdp": [PROGRESS, *MDPS], "learned": [DEFAULT, MLP, *MDPS],
           "load": [DEFAULT, MLP, PROGRESS, MLP_PROGRESS],
           "wspt": [(*WSPT[:3], "C0"), (*MLP_SYSTEM[:3], "C1")],  # default cost C0, MLP cost C1
           "queue": [DEFAULT, MLP, PROGRESS, MLP_PROGRESS, WSPT, MLP_SYSTEM]}
def load(series) -> dict:
    by = {}
    for path in {p for p, _, _, _ in series}:
        for r in json.loads(path.read_text()):
            by.setdefault((path, r["policy"], r["speed"]), {})[r["window_start"]] = r["metrics"]
    out = {}
    base_path, base_policy = series[0][:2]  # change labels are relative to the first series
    for path, policy, _, _ in series:
        for s in LOADS:
            w, base = by[(path, policy, s)], by[(base_path, base_policy, s)]
            out[(policy, s)] = {"tok_s": st.mean(m["total_tok_s"] for m in w.values()) / 1e3 / WORKERS}
            for key in ("mean", "p90", "p99"):
                k = f"{key}_ttft_ms"
                out[(policy, s)][key] = st.mean(m[k] for m in w.values())
                out[(policy, s)][key + "_change"] = st.mean(w[x][k] / base[x][k] - 1 for x in w)
    return out


def style(ax) -> None:
    ax.set_xticks(range(len(LOADS)))
    ax.set_xticklabels([f"{s:g}x" for s in LOADS])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", choices=sorted(STUDIES), default="mlp")
    ap.add_argument("--out")
    args = ap.parse_args()
    series = STUDIES[args.study]
    out = args.out or str(CODE.parent / f"final/figures/mc_{args.study}.png")
    data = load(series)

    panels = [("mean", "Mean TTFT (ms)"), ("p90", "p90 TTFT (ms)"), ("p99", "p99 TTFT (ms)"),
              ("tok_s", "Throughput per worker (k tokens/s)")]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.6))
    k = len(series)
    gap = 0.02 if k == 2 else 0.012
    width = (0.8 - gap * (k - 1)) / k
    labelled = k == 2  # one label per bar is readable for two series, clutter for five
    for ax, (key, title) in zip(axes.flat, panels):
        top = max(data[(p, s)][key] for _, p, _, _ in series for s in LOADS)
        for i, (_, policy, label, color) in enumerate(series):
            xs = [j + (i - (k - 1) / 2) * (width + gap) for j in range(len(LOADS))]
            ys = [data[(policy, s)][key] for s in LOADS]
            ax.bar(xs, ys, width, color=color, label=label)
            if labelled and i > 0 and key != "tok_s":
                for x, y, s in zip(xs, ys, LOADS):
                    c = data[(policy, s)][key + "_change"]
                    pct = round(c * 100)
                    ax.text(x, y + top * 0.015, f"{pct:+d}%".replace("-", "−") if pct else "0%",
                            ha="center", va="bottom", fontsize=7)
        style(ax)
        ax.set_title(title, fontsize=10)
        ax.set_ylim(0, top * (1.14 if labelled else 1.06))
    for ax in axes[1]:
        ax.set_xlabel("Load (multiple of the trace's arrival rate)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    ncol = 2 if k in (4, 6) else min(k, 6)
    if sum(len(x) for x in labels) > 60:  # long labels do not fit side by side
        ncol = min(ncol, {2: 1, 5: 3}.get(k, 2))
    fig.legend(handles, labels, loc="upper center", ncol=ncol, frameon=False, bbox_to_anchor=(0.5, 1.0))
    rows = -(-k // ncol)
    fig.tight_layout(rect=(0, 0, 1, {1: 0.95, 2: 0.90, 3: 0.86}[rows]))
    fig.savefig(out, dpi=300)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
