"""Run one routing policy through Dynamo's offline replay and summarize the result."""

from __future__ import annotations

import collections
import dataclasses
import json
import math
import os
import statistics
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from kvroute import FEATURE_NAMES, NUM_FEATURES

TRACE_BLOCK_SIZE = 512  # Mooncake traces hash every 512 tokens.


@dataclass(frozen=True)
class Topology:
    prefill_workers: int = 20
    decode_workers: int = 10
    # KV cache capacity per worker in tokens; None keeps the mocker default (16,384 x 64 = 1M).
    kv_tokens: int | None = None
    # KV store tier behind the prefill pool, in tokens: a host (G2) cache that prefill workers offload
    # evicted KV to and load from instead of recomputing. None = device-only reuse. With scope
    # "dp_rank_local" the size is per worker; with "cluster_shared" it is one pool for all workers.
    store_tokens: int | None = None
    store_scope: str = "dp_rank_local"
    # KVCR peer pulls: a prefill worker that lacks a prefix another prefill worker holds (on device or
    # in its host tier) copies it over instead of recomputing; the router names the peer in a
    # kv_fetch hint.
    peer_fetch: bool = False
    # Transfer speeds: KVCR pull bandwidth per source worker and its fixed delay; host-to-device
    # bandwidth of the host tier. Defaults are the mocker's.
    pull_gbps: float = 50.0
    pull_latency_ms: float = 1.0
    host_h2d_gbps: float = 32.0


@dataclass
class Policy:
    """A routing policy. `selection` and `decode_selection` are the router-policy YAML entries
    for the prefill and decode pools; None keeps Dynamo's built-in KV-aware selector there."""

    name: str
    router_mode: str = "kv_router"
    selection: dict | None = None
    decode_selection: dict | None = None
    # Extra KvRouterConfig settings (router queue, decode weights, temperature, load tracking).
    router_kwargs: dict = field(default_factory=dict)
    # Extra run_trace_replay settings, e.g. conversation_affinity for session-aware routing.
    replay_kwargs: dict = field(default_factory=dict)
    # Environment variables set for this replay only, for router settings Dynamo reads from the
    # environment (e.g. DYN_ROUTER_QUEUE_BYPASS_MIN_UNCACHED_TOKENS in the patched worktree).
    env: dict = field(default_factory=dict)


def heuristic_params() -> dict:
    """Additive cost `uncached_k + prefill_load_k` expressed as a one-layer model: the same
    shape as Dynamo's default prefill cost (new prefill tokens plus queued prefill tokens)."""
    weight = [0.0] * NUM_FEATURES
    weight[FEATURE_NAMES.index("uncached_k")] = 1.0
    weight[FEATURE_NAMES.index("prefill_load_k")] = 1.0
    return {
        "feature_mean": [0.0] * NUM_FEATURES,
        "feature_std": [1.0] * NUM_FEATURES,
        "layers": [{"weight": [weight], "bias": [0.0]}],
    }


def learned(name: str, params: dict) -> Policy:
    return Policy(name, selection={"type": "cs221-learned-cost", "parameters": params})


BASELINES = {
    "round_robin": Policy("round_robin", router_mode="round_robin"),
    # Without session IDs, sticky-min-load sends every request to the worker with the fewest
    # active requests: a pure load-aware baseline.
    "least_loaded": Policy("least_loaded", selection={"type": "dynamo-sticky-min-load"}),
    "kv_default": Policy("kv_default"),
    "two_tier": Policy("two_tier", selection={"type": "dynamo-two-tier-cost-fn"}),
    "heuristic": learned("heuristic", heuristic_params()),
}


def slice_trace(src: str | Path, dst: str | Path, start: int, count: int) -> Path:
    """Copy `count` requests starting at line `start`, rebasing timestamps to zero."""
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with open(src) as f:
        for i, line in enumerate(f):
            if i < start:
                continue
            if len(rows) == count:
                break
            rows.append(json.loads(line))
    t0 = rows[0]["timestamp"]
    with open(dst, "w") as f:
        for r in rows:
            r["timestamp"] -= t0
            f.write(json.dumps(r) + "\n")
    return dst


MOCKER_BLOCK_SIZE = 64
KV_BYTES_PER_TOKEN = 2 * 64 * 8 * 128 * 2


def _engine_args(role: str, kv_tokens: int | None = None, store_tokens: int | None = None,
                 store_scope: str = "dp_rank_local", peer_fetch: bool = False, pull_gbps: float = 50.0,
                 pull_latency_ms: float = 1.0, host_h2d_gbps: float = 32.0) -> dict:
    engine = {"worker_type": role}
    if kv_tokens is not None:
        engine["num_gpu_blocks"] = kv_tokens // MOCKER_BLOCK_SIZE
    if store_tokens is not None or peer_fetch:
        # Qwen3-32B KV in bf16: 2 (K, V) x 64 layers x 8 KV heads x 128 dims x 2 bytes; sets how long a
        # load or a pull takes.
        engine["kv_cache_bytes_per_token"] = KV_BYTES_PER_TOKEN
    if store_tokens is not None:
        # Mocker default bandwidths: 32 GB/s host-to-device per worker, 80 GB/s for a shared pool.
        store = {"scope": store_scope, "num_host_blocks": store_tokens // MOCKER_BLOCK_SIZE,
                 "h2d_bandwidth_gbps": host_h2d_gbps}
        if store_scope == "cluster_shared":
            store["kv_layout_id"] = "kvroute-shared-store"
        engine["native_host_offload"] = store
    if peer_fetch:
        engine["kvcr"] = {"latency_to_first_byte_ms": pull_latency_ms, "bandwidth_gbps": pull_gbps}
    return {"engine": engine}


def _router_config(policy: Policy, workdir: Path):
    from dynamo._core import KvRouterConfig

    roles = {"prefill": policy.selection, "decode": policy.decode_selection}
    roles = {role: sel for role, sel in roles.items() if sel is not None}
    if not roles:
        return KvRouterConfig(**policy.router_kwargs)
    workdir.mkdir(parents=True, exist_ok=True)
    # One file per process: parallel runs of the same policy must not rewrite a file another
    # run is reading.
    path = workdir / f"policy-{policy.name}-{os.getpid()}.yaml"
    path.write_text(yaml.safe_dump({"worker_selection": roles}))
    return KvRouterConfig(router_policy_config=str(path), **policy.router_kwargs)


def run(
    trace: str | Path,
    policy: Policy,
    *,
    topology: Topology = Topology(),
    speed: float = 1.0,
    concurrency: int | None = None,
    lanes: int | None = None,
    trace_format: str = "mooncake",
    agentic_profile: dict | None = None,
    execution_model: str = "Qwen/Qwen3-32B-FP8",
    snapshot_seed: int = 0,
    agentic_warmup: bool = False,
    kv_event_lag_ms: float | None = None,
    workdir: str | Path = ".kvroute",
    deterministic: bool = True,
) -> dict:
    """Replay `trace` under `policy`; return summary metrics plus slim per-request records.

    By default requests arrive at the trace timestamps divided by `speed` (open loop), so
    throughput follows the arrival rate. With `concurrency`, replay ignores timestamps and keeps
    that many requests in flight (closed loop), so throughput measures how fast the policy
    lets the cluster drain work.

    `deterministic` makes repeated runs of the same configuration identical, so differences
    between policies are not replay noise.

    `trace_format="weka"` replays agentic sessions (AgentX); with `lanes`, that many sessions run
    at once, each playing its turns and sub-agents in dependency order (closed loop over users).
    """
    from dynamo.replay import run_trace_replay

    workdir = Path(workdir)
    kwargs = dict(
        num_prefill_workers=topology.prefill_workers,
        num_decode_workers=topology.decode_workers,
        prefill_engine_args=_engine_args("prefill", topology.kv_tokens, topology.store_tokens, topology.store_scope,
                                         topology.peer_fetch, topology.pull_gbps, topology.pull_latency_ms,
                                         topology.host_h2d_gbps),
        decode_engine_args=_engine_args("decode", topology.kv_tokens),
        router_mode=policy.router_mode,
        capture_per_request=True,
        _deterministic=deterministic,
        trace_format=trace_format,
    )
    if trace_format == "mooncake":
        kwargs["trace_block_size"] = TRACE_BLOCK_SIZE  # Weka corpora carry their own block size.
    if trace_format != "mooncake":
        # Agentic replay projects every request onto one model label; timing still comes from
        # the mocker engine's timing model.
        kwargs["execution_model"] = execution_model
    if agentic_profile is not None:
        # AgentX load profile: run duration plus caps on idle time between a session's requests.
        kwargs["agentic_profile"] = agentic_profile
        # Snapshot mode: each lane starts at a seeded random cut inside a sampled session, as
        # AgentX does, so the run starts near steady state instead of at every session's turn 1.
        kwargs["agentic_snapshot"] = {"seed": snapshot_seed}
        # Warm each lane's cache before measuring, as AIPerf's AgentX preset does; without it the
        # cold first request of every lane dominates the TTFT tail (mean 1.0 s vs 0.15 s at 256 lanes).
        kwargs["agentic_warmup"] = agentic_warmup
    if kv_event_lag_ms is not None:
        # Delay before the router sees KV-cache events, as a live router does.
        kwargs["kv_event_lag_ms"] = kv_event_lag_ms
    if lanes is not None:
        kwargs["agentic_lanes"] = lanes
    elif concurrency is not None:
        kwargs["replay_concurrency"] = concurrency
    else:
        kwargs["arrival_speedup_ratio"] = speed
    if policy.router_mode == "kv_router":
        if topology.peer_fetch:
            selection = dict(policy.selection or {"type": "dynamo-default-cost-fn"})
            selection.setdefault("hints", [{"type": "kv_fetch"}])
            policy = dataclasses.replace(policy, selection=selection)
        kwargs["router_config"] = _router_config(policy, workdir)
    env = dict(policy.env)
    if topology.store_tokens is not None:
        # The patched Dynamo worktree allows a shared G2 pool behind several agentic prefill workers
        # only with this switch (upstream qualifies AgentX G2 for one worker per role).
        env["DYN_REPLAY_AGENTIC_MULTI_WORKER_G2"] = "1"
    saved = {k: os.environ.get(k) for k in env}
    os.environ.update({k: str(v) for k, v in env.items()})
    try:
        report = run_trace_replay(str(trace), **kwargs, **policy.replay_kwargs)
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    data = report.to_dict() if hasattr(report, "to_dict") else report.__dict__
    summary = data["summary"] if isinstance(data["summary"], dict) else data["summary"].__dict__
    requests = [
        {
            "uuid": r["uuid"],
            "ttft_ms": r["ttft_ms"],
            "prefill_worker": r["prefill_worker_idx"],
            "decode_worker": r["decode_worker_idx"],
            "input_length": r["input_length"],
            "output_length": r["output_length"],
            "reused_input_tokens": r["reused_input_tokens"],
            "arrival_ms": r["arrival_time_ms"],
            "done_ms": r["terminal_time_ms"],
            "session": r.get("session_id"),
            # Timeline for TTFT decomposition: prefill admitted -> KV ready at the prefill worker
            # -> admitted on the decode worker -> first token.
            "prefill_admit_ms": r.get("prefill_admit_ms"),
            "prefill_done_ms": r.get("source_held_ms"),
            "decode_admit_ms": r.get("decode_admit_ms"),
            "first_token_ms": r.get("first_token_ms"),
            # Cached prefix given up by not choosing the worker with the most overlap, in tokens.
            "regret_tokens": _prefill_regret_tokens(r),
            # Time held in the router queue before prefill selection.
            "queue_wait_ms": _prefill_hop(r).get("queue_wait_ms"),
            # Identity, for joining with the trace's block hashes.
            "request_id": r.get("request_id"),
            "play_id": r.get("play_id"),
            "phase": r.get("agentic_phase"),
            # Prompt tokens reused at the first prefill admission, by tier: device (g1) and host tier
            # (own G2 or KVCR peer pulls, which land through the host tier).
            "g1_reused": _prefill_admission(r).get("g1_reused_input_tokens"),
            "host_reused": _prefill_admission(r).get("host_reused_input_tokens"),
            # Router's view at selection: overlap on the chosen worker and on the best-cached worker.
            "selected_overlap_tokens": _blocks_to_tokens(_prefill_hop(r).get("selected_overlap_blocks")),
            "best_overlap_tokens": _blocks_to_tokens(_prefill_hop(r).get("best_available_overlap_blocks")),
        }
        for r in data["per_request"]
    ]
    return {
        "policy": policy.name,
        "speed": speed if concurrency is None and lanes is None else None,
        "concurrency": concurrency,
        "lanes": lanes,
        "metrics": _metrics(summary, requests, topology, closed_loop=concurrency is not None or lanes is not None,
                            lanes=lanes),
        "requests": requests,
    }


def _prefill_hop(record: dict) -> dict:
    for hop in record.get("routing_history") or []:
        if hop.get("pool") == "prefill":
            return hop
    return {}


def _prefill_admission(record: dict) -> dict:
    for admission in record.get("admission_history") or []:
        if admission.get("pool") == "prefill":
            return admission
    return {}


def _blocks_to_tokens(blocks: int | None) -> int | None:
    return None if blocks is None else int(blocks) * MOCKER_BLOCK_SIZE


def _prefill_regret_tokens(record: dict) -> int | None:
    blocks = _prefill_hop(record).get("overlap_regret_blocks")
    return None if blocks is None else int(blocks) * MOCKER_BLOCK_SIZE


def _full_lanes_end(requests: list[dict], lanes: int) -> float:
    """Last time all `lanes` sessions were active; after it the replay is draining."""
    spans: dict = {}
    for r in requests:
        if r["done_ms"] is None:
            continue
        lo, hi = spans.get(r["session"], (r["arrival_ms"], r["done_ms"]))
        spans[r["session"]] = (min(lo, r["arrival_ms"]), max(hi, r["done_ms"]))
    events = sorted([(lo, 1) for lo, _ in spans.values()] + [(hi, -1) for _, hi in spans.values()])
    active, last_full = 0, events[0][0]
    for t, delta in events:
        active += delta
        if active >= lanes:
            last_full = t
        elif delta < 0 and active == lanes - 1:
            last_full = t
    return last_full


def steady_throughput(requests: list[dict], warmup: float = 0.2, lanes: int | None = None) -> float:
    """Closed-loop tokens/s while the cluster holds the full in-flight count.

    Concurrency stays full until the last request is admitted; after that the run drains and
    tokens/s falls, so whole-run averages understate throughput by tens of percent on short
    windows. Count tokens of requests that finish between the end of warm-up and the last
    admission.
    """
    start = min(r["arrival_ms"] for r in requests)
    end = _full_lanes_end(requests, lanes) if lanes else max(r["arrival_ms"] for r in requests)
    lo = start + warmup * (end - start)
    tokens = sum(
        r["input_length"] + r["output_length"]
        for r in requests
        if r["done_ms"] is not None and lo <= r["done_ms"] <= end
    )
    return tokens / ((end - lo) / 1000.0) if end > lo else math.nan


def _shares(requests: list[dict], key: str, workers: int) -> list[int]:
    share = collections.Counter(r[key] for r in requests)
    return [share.get(w, 0) for w in range(workers)]


def _metrics(summary: dict, requests: list[dict], topology: Topology, closed_loop: bool,
             lanes: int | None = None) -> dict:
    counts = _shares(requests, "prefill_worker", topology.prefill_workers)
    decode_counts = _shares(requests, "decode_worker", topology.decode_workers)
    n = max(len(requests), 1)
    mean = statistics.fmean(counts)
    return {
        "steady_tok_s": steady_throughput(requests, lanes=lanes) if closed_loop else math.nan,
        "decode_max_share": max(decode_counts) / n,
        "mean_ttft_ms": summary["mean_ttft_ms"],
        "p50_ttft_ms": summary["median_ttft_ms"],
        "p90_ttft_ms": summary["p90_ttft_ms"],
        "p99_ttft_ms": summary["p99_ttft_ms"],
        "mean_e2e_ms": summary["mean_e2e_latency_ms"],
        "total_tok_s": summary["total_throughput_tok_s"],
        "output_tok_s": summary["output_throughput_tok_s"],
        "req_s": summary["request_throughput_rps"],
        "prefix_reuse": summary["prefix_cache_reused_ratio"],
        "max_worker_share": max(counts) / n,
        "worker_share_cv": (statistics.pstdev(counts) / mean) if mean else math.nan,
        "worker_counts": counts,
    }


def run_logged(trace, params: dict, log_path: Path, router_kwargs: dict | None = None, **kwargs) -> dict:
    """Run the learned-cost policy with decision logging; return the run plus the log path.
    `router_kwargs` runs it inside other router settings, e.g. the router queue."""
    if log_path.exists():
        os.remove(log_path)
    policy = learned(kwargs.pop("name", "collect"), {**params, "log_path": str(log_path)})
    policy.router_kwargs = dict(router_kwargs or {})
    result = run(trace, policy, **kwargs)
    result["log_path"] = str(log_path)
    return result


def join_log(result: dict) -> tuple[list[list[float]], list[float], dict]:
    """Join logged routing decisions with per-request TTFT on the request id.

    A request can be logged more than once (for example when it waits in the router queue and
    is re-selected); the last decision is the one that dispatched it.
    """
    last = {}
    with open(result["log_path"]) as f:
        for line in f:
            d = json.loads(line)
            if d.get("rid"):
                last[d["rid"]] = d
    # The selector acts when a request leaves the router queue. The time it waited there is the same
    # whichever worker it picks, so the target is TTFT after dispatch.
    ttft = {r["uuid"]: None if r["ttft_ms"] is None else r["ttft_ms"] - (r["queue_wait_ms"] or 0.0)
            for r in result["requests"]}
    x, y = [], []
    for rid, d in last.items():
        if rid in ttft and ttft[rid] is not None:
            x.append(d["features"][d["chosen"]])
            y.append(ttft[rid])
    stats = {
        "logged_requests": len(last),
        "joined": len(x),
        "explore_frac": sum(d["explore"] for d in last.values()) / max(len(last), 1),
    }
    return x, y, stats
