"""3C breakdown of prefix-cache misses on the Mooncake tool-agent trace (18P/12D, held-out windows).

The same split as scripts/miss_breakdown.py (AgentX), per request, in tokens:
  local hit    reused from the chosen prefill worker's device KV
  conflict     recomputed although the router saw them cached on another prefill worker
  capacity     recomputed although an earlier request in the window had computed them; cached nowhere now
  compulsory   never computed before in the window: new content
"Computed before" is exact: each trace line carries the prompt's 512-token block hashes, and a block
counts as computed once any request admitted to prefill earlier in the same window contained it.
Every window starts with empty caches, so the window's first requests are compulsory by construction;
`report` also gives the split without the first 1,000 requests of each window as a check.

The replay is deterministic, so each configuration's mean TTFT must equal the screen's
(results/mooncake/toolagent/18p12d/screen/results.json); `report` checks that.

    python scripts/mooncake_miss_breakdown.py run --jobs 8
    python scripts/mooncake_miss_breakdown.py report

Results: results/mooncake/toolagent/18p12d/miss_breakdown/{records/*.json.gz, breakdown.md, breakdown.json}.
"""

import argparse
import gzip
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from kvroute import sim

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results/mooncake/toolagent"
OUT = BASE / "18p12d/miss_breakdown"
SCREEN = BASE / "18p12d/screen/results.json"
STARTS = [12000, 14000, 16000, 18000, 19608]
SPEEDS = [16, 20, 27, 30]
PROG = {"router_prefill_load_model": "ais"}
QUEUE = {"router_queue_threshold": 0.25, "router_queue_policy": "wspt"}
POLICIES = {
    "kv_default": sim.BASELINES["kv_default"],
    "progress": sim.Policy("progress", router_kwargs=PROG),
    "progress_queue_wspt": sim.Policy("progress_queue_wspt", router_kwargs={**PROG, **QUEUE}),
}
LABELS = {"kv_default": "Default router", "progress": "Progress-aware load",
          "progress_queue_wspt": "Progress-aware load + queue, WSPT"}
PARTS = ["local", "conflict", "capacity", "compulsory"]
WARMUP = 1000


def window(start: int) -> Path:
    return BASE / "windows" / f"window_{start}.jsonl"


def run_one(job):
    name, speed, start = job
    out = sim.run(str(window(start)), POLICIES[name], topology=sim.Topology(18, 12), speed=speed,
                  workdir=f"/tmp/kvroute_mc_breakdown/{name}_{speed}_{start}")
    path = OUT / "records" / f"{name}_x{speed}_w{start}.json.gz"
    path.parent.mkdir(parents=True, exist_ok=True)
    keep = ("uuid", "ttft_ms", "input_length", "reused_input_tokens", "best_overlap_tokens", "prefill_admit_ms",
            "arrival_ms", "queue_wait_ms")
    with gzip.open(path, "wt") as f:
        json.dump({"metrics": out["metrics"], "requests": [{k: r[k] for k in keep} for r in out["requests"]]}, f)
    return name, speed, start


def line_of(uuid: str) -> int:
    """Trace line of a replayed request: the replay numbers requests from 1 in trace order."""
    return int(uuid.replace("-", ""), 16) - 1


def classify_each(requests: list[dict], hashes: list[list[int]]):
    """Yield (uuid, line, tokens per part, reused beyond seen) for every request with a TTFT, in
    prefill admission order."""
    admitted = sorted((r for r in requests if r["prefill_admit_ms"] is not None), key=lambda r: r["prefill_admit_ms"])
    seen: set[int] = set()
    for r in admitted:
        line = line_of(r["uuid"])
        blocks = hashes[line]
        ever = 0
        for h in blocks:
            if h not in seen:
                break
            ever += 1
        ever = min(ever * sim.TRACE_BLOCK_SIZE, r["input_length"])
        if r["ttft_ms"] is not None:
            inp, reused = r["input_length"], r["reused_input_tokens"]
            best = r["best_overlap_tokens"] or 0
            recomputed = inp - reused
            conflict = min(max(best - reused, 0), recomputed)
            capacity = min(max(ever - max(best, reused), 0), recomputed - conflict)
            parts = dict(zip(PARTS, (reused, conflict, capacity, recomputed - conflict - capacity)))
            # Reuse needs an earlier computation; more than a block beyond it means the join is wrong.
            yield r["uuid"], line, parts, reused > ever + sim.TRACE_BLOCK_SIZE
        seen.update(blocks)


def classify(requests: list[dict], hashes: list[list[int]], skip: int = 0) -> dict:
    """Mean tokens per request in each part; requests are trace lines `skip` and later."""
    sums = dict.fromkeys(PARTS, 0.0)
    n = over = 0
    for _, line, parts, beyond in classify_each(requests, hashes):
        if line >= skip:
            n += 1
            over += beyond
            for part, value in parts.items():
                sums[part] += value
    return {k: v / n for k, v in sums.items()} | {"n": n, "reused_beyond_seen": over}


def report():
    hashes = {s: [json.loads(line)["hash_ids"] for line in open(window(s))] for s in STARTS}
    screen = {(r["policy"], r["speed"], r["window_start"]): r["metrics"]["mean_ttft_ms"]
              for r in json.loads(SCREEN.read_text())} if SCREEN.exists() else {}
    rows, checks = {}, []
    for name in POLICIES:
        for speed in SPEEDS:
            per = {"all": [], "warm": []}
            ttft = []
            for start in STARTS:
                path = OUT / "records" / f"{name}_x{speed}_w{start}.json.gz"
                with gzip.open(path, "rt") as f:
                    data = json.load(f)
                reqs = data["requests"]
                per["all"].append(classify(reqs, hashes[start]))
                per["warm"].append(classify(reqs, hashes[start], skip=WARMUP))
                mean = data["metrics"]["mean_ttft_ms"]
                ttft.append(mean)
                ref = screen.get((name, speed, start))
                checks.append({"run": path.name, "mean_ttft_ms": mean, "screen_mean_ttft_ms": ref,
                               "matches_screen": None if ref is None else abs(mean - ref) < 1e-6 * max(1.0, ref),
                               "reused_beyond_seen": per["all"][-1]["reused_beyond_seen"]})
            row = {f"{scope}_{k}": float(np.mean([m[k] for m in ms])) for scope, ms in per.items() for k in PARTS}
            rows[f"{name}_x{speed}"] = row | {"policy": name, "speed": speed, "mean_ttft_ms": float(np.mean(ttft))}
    (OUT / "breakdown.json").write_text(json.dumps({"rows": rows, "checks": checks}, indent=1))

    def table(scope: str) -> list[str]:
        lines = ["| load | router | local hit | conflict | capacity | compulsory | recomputed | conflict share of recomputed | mean TTFT ms |",
                 "|---" * 9 + "|"]
        for speed in SPEEDS:
            for name in POLICIES:
                row = rows[f"{name}_x{speed}"]
                rec = sum(row[f"{scope}_{p}"] for p in PARTS[1:])
                lines.append(f"| {speed}x | {LABELS[name]} | " + " | ".join(f"{row[f'{scope}_{p}'] / 1e3:.2f}" for p in PARTS)
                             + f" | {rec / 1e3:.2f} | {100 * row[f'{scope}_conflict'] / rec:.0f}% | {row['mean_ttft_ms']:.0f} |")
        return lines

    matched = [c["matches_screen"] for c in checks if c["matches_screen"] is not None]
    lines = ["# Prompt tokens per request by source, Mooncake tool-agent trace, 18P/12D (thousands)", "",
             "Mean over the five held-out 4,000-request windows; mean TTFT is over all requests of the window.", "",
             "## All requests", "", *table("all"), "",
             f"## Without the first {WARMUP} requests of each window (caches start empty)", "", *table("warm"), "",
             f"Checks: mean TTFT equals the screen's in {sum(matched)} of {len(matched)} runs; "
             f"requests reusing more than a block beyond what the window had computed: "
             f"{sum(c['reused_beyond_seen'] for c in checks)}."]
    (OUT / "breakdown.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "report"])
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    if a.cmd == "run":
        jobs = [(n, s, w) for n in POLICIES for s in SPEEDS for w in STARTS]
        with ProcessPoolExecutor(a.jobs, mp_context=mp.get_context("spawn")) as pool:
            for name, speed, start in pool.map(run_one, jobs):
                print("saved", name, speed, start, flush=True)
    else:
        report()


if __name__ == "__main__":
    main()
