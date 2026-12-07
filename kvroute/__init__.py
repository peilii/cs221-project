"""kvroute: learn and evaluate prefill routing policies for Dynamo in the replay simulator."""

# Must match FEATURE_NAMES in router-plugin/src/lib.rs. Token quantities are in thousands.
FEATURE_NAMES = [
    "isl_k",
    "cached_k",
    "uncached_k",
    "hit_ratio",
    "cache_gap_k",
    "prefill_load_k",
    "rel_prefill_load_k",
    "active_requests",
    # Whole-candidate-set pressure, the same for every worker in one decision.
    "mean_prefill_load_k",
    "idle_frac",
    "num_workers_div20",
    "rel_active_requests",
    # Request tokens / worker KV capacity in tokens (0 when unknown).
    "isl_over_capacity",
    # Projected KV footprint from the load input (decode_cost_blocks), in thousands of tokens.
    "decode_cost_k",
    # 1 while the worker has prefill in flight.
    "busy",
    # Cached tokens minus the most any other worker holds: > 0 on the only worker with the longest
    # prefix, 0 when tied for it, < 0 when behind.
    "cache_lead_k",
]
NUM_FEATURES = len(FEATURE_NAMES)
