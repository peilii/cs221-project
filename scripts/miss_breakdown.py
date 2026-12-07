"""Where the prompt tokens of each request come from: a 3C breakdown of prefix-cache misses.

For every steady-state request (arrival >= 300 s), its prompt tokens split into:
  local hit     reused from the chosen prefill worker's device KV
  tier served   restored from a KV tier instead of recomputed (own host tier or a KVCR peer pull)
  conflict      recomputed although the router saw them cached on another prefill worker
  capacity      recomputed although they had been computed before (in this play), cached nowhere now
  compulsory    never computed before: new content
"Computed before" is exact: the trace gives each request's prompt block hashes; a block counts as
computed once any earlier request of the same play (prefill admission order) contained it.

    python scripts/miss_breakdown.py run --seeds 0,1 --jobs 4     # replay and save records
    python scripts/miss_breakdown.py report                       # table + figure from saved records

Results: results/c256/miss_breakdown/{records/*.json.gz, breakdown.md, breakdown.json}.
"""

import argparse
import gzip
import json
import multiprocessing as mp
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from kvroute import sim

import train_steady as ts

OUT = Path(__file__).resolve().parents[1] / "results" / "c256" / "miss_breakdown"
LANES = 512
PROG_WSPT = {"router_prefill_load_model": "ais", "router_queue_threshold": 0.25, "router_queue_policy": "wspt"}
BYPASS = {"DYN_ROUTER_QUEUE_BYPASS_MIN_UNCACHED_TOKENS": 64_000}
DEFAULT = sim.BASELINES["kv_default"]
IMPROVED = sim.Policy("progress_busy0.25_wspt_bypass64k", router_kwargs=PROG_WSPT, env=BYPASS)
# (key, label, policy, topology)
CONFIGS = [
    ("20p10d_default", "20P/10D default", DEFAULT, sim.Topology(20, 10, ts.KV)),
    ("8p6d_default", "8P/6D default", DEFAULT, sim.Topology(8, 6, ts.KV)),
    ("8p6d_improved", "8P/6D improved router", IMPROVED, sim.Topology(8, 6, ts.KV)),
    ("8p6d_store", "8P/6D default + host tier & peer pulls", DEFAULT, sim.Topology(8, 6, ts.KV, 32_000_000, peer_fetch=True)),
    ("6p6d_default", "6P/6D default", DEFAULT, sim.Topology(6, 6, ts.KV)),
    ("6p6d_host", "6P/6D default + host tier", DEFAULT, sim.Topology(6, 6, ts.KV, 32_000_000)),
]
PARTS = ["local", "tier", "conflict", "capacity", "compulsory"]


def run_one(job):
    key, seed = job
    _, _, policy, topology = next(c for c in CONFIGS if c[0] == key)
    out = sim.run(str(ts.TEST), policy, topology=topology, lanes=LANES, trace_format="weka", agentic_profile=ts.PROFILE,
                  agentic_warmup=True, kv_event_lag_ms=ts.LAG_MS, snapshot_seed=seed, workdir="/tmp/kvroute_miss_breakdown")
    path = OUT / "records" / f"{key}_s{seed}.json.gz"
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt") as f:
        json.dump(out["requests"], f)
    return key, seed


REQ = re.compile(r"weka:([0-9a-f]+):request:outer:(\d+)(?::inner:(\d+))?$")


def trace_hashes() -> dict:
    """(session namespace, outer index, inner index or None) -> prompt block hashes.

    The replay names a JSONL session by the first 16 hex digits of blake3("<file name>#<6-digit line
    index>") (aisim-core `replay/loadgen/weka.rs`, `namespace`)."""
    import blake3

    table = {}
    with open(ts.TEST) as f:
        for index, line in enumerate(f):
            session = json.loads(line)
            sid = blake3.blake3(f"{Path(ts.TEST).name}#{index:06}".encode()).hexdigest()[:16]
            for i, req in enumerate(session["requests"]):
                if req.get("type") == "subagent":
                    for j, inner in enumerate(req.get("requests") or []):
                        table[(sid, i, j)] = inner.get("hash_ids") or []
                else:
                    table[(sid, i, None)] = req.get("hash_ids") or []
    return table


def classify(records: list[dict], hashes: dict) -> tuple[dict, dict]:
    """Mean tokens per steady-state request in each part, plus checks."""
    records = sorted((r for r in records if r["prefill_admit_ms"] is not None), key=lambda r: r["prefill_admit_ms"])
    t0 = min(r["arrival_ms"] for r in records)
    seen: dict[str, set] = {}
    sums = dict.fromkeys(PARTS, 0.0)
    n = unmatched = over = 0
    ttft = []
    for r in records:
        m = REQ.match(r.get("request_id") or "")
        blocks = hashes.get((m.group(1), int(m.group(2)), None if m.group(3) is None else int(m.group(3)))) if m else None
        play = seen.setdefault(r["play_id"], set())
        ever = 0
        if blocks is not None:
            for h in blocks:
                if h not in play:
                    break
                ever += 1
            ever = min(ever * sim.MOCKER_BLOCK_SIZE, r["input_length"])
        if r["arrival_ms"] - t0 >= ts.STEADY_FROM_S * 1e3 and r["ttft_ms"] is not None:
            n += 1
            if blocks is None:
                unmatched += 1
            inp, reused = r["input_length"], r["reused_input_tokens"]
            host = r.get("host_reused") or 0
            best = r.get("best_overlap_tokens") or 0
            recomputed = inp - reused
            conflict = min(max(best - reused, 0), recomputed)
            capacity = min(max(ever - max(best, reused), 0), recomputed - conflict)
            over += reused > ever + sim.MOCKER_BLOCK_SIZE
            for part, value in zip(PARTS, (reused - host, host, conflict, capacity, recomputed - conflict - capacity)):
                sums[part] += value
            ttft.append(r["ttft_ms"])
        if blocks is not None:
            play.update(blocks)
    means = {k: v / n for k, v in sums.items()}
    means["ttft_ms"] = float(np.mean(ttft))
    return means, {"n": n, "unmatched": unmatched, "reused_beyond_seen": over}


def report():
    hashes = trace_hashes()
    rows, checks = {}, {}
    for key, label, _, _ in CONFIGS:
        per_seed = []
        for path in sorted((OUT / "records").glob(f"{key}_s*.json.gz")):
            with gzip.open(path, "rt") as f:
                means, check = classify(json.load(f), hashes)
            per_seed.append(means)
            checks[path.name] = check
        rows[key] = {k: float(np.mean([m[k] for m in per_seed])) for k in per_seed[0]} | {"label": label, "seeds": len(per_seed)}
    (OUT / "breakdown.json").write_text(json.dumps({"rows": rows, "checks": checks}, indent=1))
    lines = [f"# Prompt tokens per steady-state request by source, AgentX test sessions, {LANES} sessions (thousands)", "",
             "| configuration | local hit | tier served | conflict | capacity | compulsory | recomputed | mean TTFT ms |",
             "|---" * 8 + "|"]
    for key, row in rows.items():
        rec = row["conflict"] + row["capacity"] + row["compulsory"]
        lines.append(f"| {row['label']} | " + " | ".join(f"{row[p] / 1e3:.2f}" for p in PARTS) + f" | {rec / 1e3:.2f} | {row['ttft_ms']:.0f} |")
    lines += ["", "Checks per run (steady requests, without trace match, reused beyond blocks seen in the play):", ""]
    lines += [f"- {name}: n={c['n']}, unmatched={c['unmatched']}, reused_beyond_seen={c['reused_beyond_seen']}" for name, c in checks.items()]
    (OUT / "breakdown.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    plot(rows)


def plot(rows: dict):
    """Stacked bars of the prompt tokens per request that the chosen worker's GPU cache did not serve."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    text, muted, grid = "#191919", "#666666", "#e6e6e6"
    # Reference categorical palette, fixed order, validated for adjacent pairs (light surface).
    parts = [("compulsory", "Compulsory: new content", "#257de0", "white"),
             ("capacity", "Capacity: evicted everywhere", "#f47230", text),
             ("conflict", "Conflict: cached on another worker", "#00b894", text),
             ("tier", "Served by a KV tier instead", "#f2a600", text)]
    keys = list(rows)[::-1]
    fig, ax = plt.subplots(figsize=(9.2, 4.3), dpi=200)
    for y, key in enumerate(keys):
        row, left = rows[key], 0.0
        for part, _, color, ink in parts:
            width = row[part] / 1e3
            if width > 0:
                ax.barh(y, width, left=left, height=0.6, color=color, edgecolor="white", linewidth=1.5)
                if width >= 1.6:
                    ax.text(left + width / 2, y, f"{width:.1f}", ha="center", va="center", fontsize=8, color=ink)
            left += width
        recomputed = (row["conflict"] + row["capacity"] + row["compulsory"]) / 1e3
        ax.text(left + 0.3, y, f"{recomputed:.1f}k recomputed  |  TTFT {row['ttft_ms']:,.0f} ms", va="center",
                fontsize=8, color=text)
    ax.set_yticks(range(len(keys)), [rows[k]["label"] for k in keys], fontsize=8.5, color=text)
    ax.set_xlabel("Prompt tokens per request not served by the chosen worker's GPU cache (thousands)",
                  fontsize=8.5, color=muted)
    ax.set_xlim(0, 36)
    ax.xaxis.grid(True, color=grid, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(grid)
    ax.tick_params(axis="x", colors=muted, labelsize=8)
    ax.tick_params(axis="y", length=0)
    handles = [matplotlib.patches.Patch(color=c, label=label) for _, label, c, _ in parts]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.42, 1.0), ncol=4, frameon=False, fontsize=7.8,
              handlelength=1.2, columnspacing=1.2, labelcolor=text)
    fig.tight_layout()
    fig.savefig(OUT / "breakdown.png")
    fig.savefig(OUT / "breakdown.svg")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "report"])
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    if a.cmd == "run":
        jobs = [(key, int(s)) for key, *_ in CONFIGS for s in a.seeds.split(",")]
        with ProcessPoolExecutor(a.jobs, mp_context=mp.get_context("spawn")) as pool:
            for key, seed in pool.map(run_one, jobs):
                print("saved", key, seed, flush=True)
    else:
        report()


if __name__ == "__main__":
    main()
