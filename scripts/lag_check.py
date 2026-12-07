"""Does KV-event lag make the AgentX simulator agree with live? 20P/10D, 16M KV, held-out sessions.

    python scripts/lag_check.py
"""

import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from kvroute import sim

AGX = Path(__file__).resolve().parents[1].parent / "data" / "agentx_weka" / "test_sessions.jsonl"
PROF = {"duration_seconds": 600, "tree_idle_cap_seconds": 300, "global_idle_cap_seconds": 10}
POL = {
    "kv_default": sim.BASELINES["kv_default"],
    "dynamo_c32_l1": sim.Policy("c32", selection={"type": "dynamo-default-cost-fn",
                                                  "parameters": {"overlap_score_credit": 32.0, "prefill_load_scale": 1.0}}),
}


def job(spec):
    name, lanes, lag = spec
    m = sim.run(str(AGX), POL[name], topology=sim.Topology(20, 10, 16_000_000), lanes=lanes, trace_format="weka",
                agentic_profile=PROF, agentic_warmup=True, kv_event_lag_ms=lag, workdir="/tmp/kvroute_lag")["metrics"]
    return spec, m


def main() -> None:
    specs = [(n, lanes, lag) for lag in (0.0, 50.0, 200.0, 1000.0) for lanes in (256, 512) for n in POL]
    with ProcessPoolExecutor(6, mp_context=mp.get_context("spawn")) as pool:
        res = dict(pool.map(job, specs))
    print("| KV event lag | lanes | credit 32 vs default: tput | p50 | mean | p90 |")
    print("|---|---|---|---|---|---|")
    for lag in (0.0, 50.0, 200.0, 1000.0):
        for lanes in (256, 512):
            a, b = res[("dynamo_c32_l1", lanes, lag)], res[("kv_default", lanes, lag)]
            d = lambda k: (a[k] / b[k] - 1) * 100
            print(f"| {lag:g} ms | {lanes} | {d('steady_tok_s'):+.1f}% | {d('p50_ttft_ms'):+.1f}% | {d('mean_ttft_ms'):+.1f}% | {d('p90_ttft_ms'):+.1f}% |")
    print("live (AIPerf 0.14): 256 sessions tput -0.5% p50 +6.7% mean +5.0% p90 +12.1%; 512 sessions tput -0.3% p50 +8.9% mean +8.6% p90 +26.3%")


if __name__ == "__main__":
    main()
