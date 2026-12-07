"""Screen Dynamo-native routing settings for AgentX at 256 concurrent sessions in the calibrated
simulator (20P/10D, 16M KV, AgentX profile, warmup, 50 ms KV-event lag), averaged over snapshot
seeds so that differences can be told from noise.

    python scripts/c256_screen.py OUT_DIR [--seeds 0,1,2] [--lanes 256]
"""

import json
import multiprocessing as mp
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from kvroute import sim

AGX = Path(__file__).resolve().parents[1].parent / "data" / "agentx_weka" / "test_sessions.jsonl"
PROF = {"duration_seconds": 600, "tree_idle_cap_seconds": 300, "global_idle_cap_seconds": 10}


def dyn(credit=1.0, scale=1.0, **extra):
    return {"type": "dynamo-default-cost-fn",
            "parameters": {"overlap_score_credit": credit, "prefill_load_scale": scale, **extra}}


CANDIDATES_ROUND1 = [
    sim.Policy("kv_default"),
    sim.Policy("yaml_default_c1_l1", selection=dyn()),
    sim.Policy("load_scale_2", selection=dyn(scale=2.0)),
    sim.Policy("load_scale_4", selection=dyn(scale=4.0)),
    sim.Policy("load_scale_8", selection=dyn(scale=8.0)),
    sim.Policy("temperature_0.1", router_kwargs={"router_temperature": 0.1}),
    sim.Policy("temperature_0.5", router_kwargs={"router_temperature": 0.5}),
    sim.Policy("queue_1_fcfs", router_kwargs={"router_queue_threshold": 1.0}),
    sim.Policy("queue_4_fcfs", router_kwargs={"router_queue_threshold": 4.0}),
    sim.Policy("queue_16_fcfs", router_kwargs={"router_queue_threshold": 16.0}),
    sim.Policy("queue_4_wspt", router_kwargs={"router_queue_threshold": 4.0, "router_queue_policy": "wspt"}),
    sim.Policy("queue_16_wspt", router_kwargs={"router_queue_threshold": 16.0, "router_queue_policy": "wspt"}),
    sim.Policy("decode_req_weight_32", router_kwargs={"decode_active_request_weight": 32.0}),
    sim.Policy("decode_least_loaded", decode_selection={"type": "dynamo-sticky-min-load"}),
    sim.Policy("track_output_blocks", router_kwargs={"router_track_output_blocks": True}),
    sim.Policy("no_assume_kv_reuse", router_kwargs={"router_assume_kv_reuse": False}),
]

WSPT = lambda t: {"router_queue_threshold": t, "router_queue_policy": "wspt"}
CANDIDATES_ROUND2 = [
    sim.Policy("kv_default"),
    *[sim.Policy(f"queue_{t:g}_wspt", router_kwargs=WSPT(t)) for t in (1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0)],
    sim.Policy("queue_0_wspt", router_kwargs=WSPT(0.0)),
    sim.Policy("queue_8_wspt_scale_0.5", selection=dyn(scale=0.5), router_kwargs=WSPT(8.0)),
    sim.Policy("queue_8_wspt_scale_2", selection=dyn(scale=2.0), router_kwargs=WSPT(8.0)),
    sim.Policy("queue_8_wspt_credit_2", selection=dyn(credit=2.0), router_kwargs=WSPT(8.0)),
]
CONV = lambda mode, ttl=300: {"conversation_affinity": {"mode": mode, "ttl_seconds": ttl}}
CANDIDATES_ROUND3 = [
    sim.Policy("kv_default"),
    sim.Policy("conv_session", replay_kwargs=CONV("session")),
    sim.Policy("conv_session_ttl60", replay_kwargs=CONV("session", 60)),
    sim.Policy("conv_sibling_group", replay_kwargs=CONV("sibling_group")),
    sim.Policy("queue_0_wspt", router_kwargs=WSPT(0.0)),
    sim.Policy("conv_session+queue_0_wspt", router_kwargs=WSPT(0.0), replay_kwargs=CONV("session")),
    sim.Policy("conv_sibling_group+queue_0_wspt", router_kwargs=WSPT(0.0), replay_kwargs=CONV("sibling_group")),
]
CANDIDATES = (CANDIDATES_ROUND3 if "--round3" in sys.argv else
              CANDIDATES_ROUND2 if "--round2" in sys.argv else CANDIDATES_ROUND1)


def job(spec):
    idx, lanes, seed = spec
    pol = CANDIDATES[idx]
    try:
        m = sim.run(str(AGX), pol, topology=sim.Topology(20, 10, 16_000_000), lanes=lanes, trace_format="weka",
                    agentic_profile=PROF, agentic_warmup=True, kv_event_lag_ms=50.0, snapshot_seed=seed,
                    workdir="/tmp/kvroute_c256")["metrics"]
        return spec, {k: m[k] for k in ("steady_tok_s", "req_s", "mean_ttft_ms", "p50_ttft_ms", "p90_ttft_ms", "p99_ttft_ms", "prefix_reuse")}
    except Exception as e:  # a setting this build rejects
        return spec, {"error": f"{type(e).__name__}: {str(e)[:160]}"}


def main() -> None:
    args = [a for a in sys.argv[1:] if a not in ("--round2", "--round3")]
    seeds, lanes = [0, 1, 2], 256
    if "--seeds" in args:
        i = args.index("--seeds"); seeds = [int(x) for x in args[i + 1].split(",")]; del args[i:i + 2]
    if "--lanes" in args:
        i = args.index("--lanes"); lanes = int(args[i + 1]); del args[i:i + 2]
    out = Path(args[0]); out.mkdir(parents=True, exist_ok=True)
    specs = [(i, lanes, s) for s in seeds for i in range(len(CANDIDATES))]
    with ProcessPoolExecutor(6, mp_context=mp.get_context("spawn")) as pool:
        res = dict(pool.map(job, specs))
    (out / "results.json").write_text(json.dumps({f"{CANDIDATES[i].name}|{l}|{s}": v for (i, l, s), v in res.items()}, indent=1))
    rows = []
    for i, pol in enumerate(CANDIDATES):
        per = [(res[(i, lanes, s)], res[(0, lanes, s)]) for s in seeds]
        if any("error" in a for a, _ in per):
            rows.append((9, f"| {pol.name} | error: {next(a['error'] for a, _ in per if 'error' in a)} |||||||"))
            continue
        d = {k: [a[k] / b[k] - 1 for a, b in per] for k in ("steady_tok_s", "mean_ttft_ms", "p50_ttft_ms", "p90_ttft_ms", "p99_ttft_ms")}
        f = lambda k: f"{np.mean(d[k]) * 100:+.1f}% ({min(d[k]) * 100:+.1f}..{max(d[k]) * 100:+.1f})"
        rows.append((np.mean(d["mean_ttft_ms"]), f"| {pol.name} | {f('steady_tok_s')} | {f('mean_ttft_ms')} | {f('p50_ttft_ms')} | {f('p90_ttft_ms')} | {f('p99_ttft_ms')} | {np.mean([a['prefix_reuse'] for a, _ in per]):.3f} |"))
    rows.sort(key=lambda x: x[0])
    base = [res[(0, lanes, s)] for s in seeds]
    md = [f"# AgentX {lanes} sessions, calibrated simulator, seeds {seeds} (change vs built-in kv_default per seed: mean (min..max))\n",
          f"kv_default absolute (mean over seeds): req/s {np.mean([b['req_s'] for b in base]):.2f}, TTFT mean {np.mean([b['mean_ttft_ms'] for b in base]):.0f} / p50 {np.mean([b['p50_ttft_ms'] for b in base]):.0f} / p90 {np.mean([b['p90_ttft_ms'] for b in base]):.0f} / p99 {np.mean([b['p99_ttft_ms'] for b in base]):.0f} ms\n",
          "| setting | throughput | mean TTFT | p50 | p90 | p99 | reuse |", "|---|---|---|---|---|---|---|"] + [r for _, r in rows]
    (out / "SCREEN.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
