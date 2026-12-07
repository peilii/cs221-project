"""Dump per-request records for kv_default and the best policy, to see where large requests lose."""
import json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
sys.path.insert(0, "/home/peili/workspace/stanford/cs221/project/code/scripts")
from kvroute import sim
import train_steady as ts

OUT = Path(sys.argv[1])
prog = {"router_prefill_load_model": "ais"}
POL = {
    "kv_default": sim.BASELINES["kv_default"],
    "best": sim.Policy("progress_busy0.25_wspt", router_kwargs={**prog, "router_queue_threshold": 0.25, "router_queue_policy": "wspt"}),
}

def job(args):
    name, seed = args
    out = sim.run(str(ts.TEST), POL[name], topology=sim.Topology(ts.PREFILL, ts.DECODE, ts.KV), lanes=ts.LANES,
                  trace_format="weka", agentic_profile=ts.PROFILE, agentic_warmup=True, kv_event_lag_ms=ts.LAG_MS,
                  snapshot_seed=seed, workdir=f"/tmp/kvroute_bypass_{name}_{seed}")
    (OUT / f"{name}_s{seed}.json").write_text(json.dumps(out["requests"]))
    return name, seed

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    seeds = [int(x) for x in sys.argv[2].split(",")]
    with ProcessPoolExecutor(4) as ex:
        for r in ex.map(job, [(n, s) for s in seeds for n in POL]):
            print(r, flush=True)
