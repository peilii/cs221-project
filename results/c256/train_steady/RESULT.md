# Steady-state-trained policy, AgentX test sessions, 256 sessions, 20P/10D, seeds [0, 1, 2, 3]

Steady state = arrivals at 300 s or later. Change vs Dynamo's KV router per seed, averaged (min..max). `all_*` = every request, including the start-up congestion.

| policy | req_s | mean | p50 | p90 | p99 | all_mean | all_p90 | reuse | share CV |
|---|---|---|---|---|---|---|---|---|---|
| kv_default | +0.0% (+0.0..+0.0) | +0.0% (+0.0..+0.0) | +0.0% (+0.0..+0.0) | +0.0% (+0.0..+0.0) | +0.0% (+0.0..+0.0) | +0.0% (+0.0..+0.0) | +0.0% (+0.0..+0.0) | 0.954 | 0.33 |
| trained_best | +0.2% (-0.0..+0.4) | -0.6% (-5.0..+1.6) | +0.5% (-0.3..+1.1) | +0.4% (-4.8..+3.2) | -0.4% (-1.6..+0.5) | -1.2% (-5.1..+1.1) | -0.9% (-7.2..+4.1) | 0.957 | 0.29 |
| trained_mean | -0.0% (-0.2..+0.1) | +3.0% (-0.2..+5.8) | +0.9% (-0.0..+1.9) | +4.4% (+2.5..+9.1) | +1.9% (-0.2..+5.0) | +1.3% (-1.9..+3.8) | +3.1% (+1.5..+6.5) | 0.957 | 0.31 |

kv_default absolute (mean over seeds): req_s 7.02, mean 158.48, p50 61.81, p90 297.19, p99 1605.60, all_mean 153.09, all_p90 286.33

Best weights (relative to uncached_k): {'isl_k': -0.42, 'cached_k': -0.338, 'uncached_k': 1.0, 'hit_ratio': -1.331, 'cache_gap_k': 0.351, 'prefill_load_k': 1.128, 'rel_prefill_load_k': -0.453, 'active_requests': 0.079, 'mean_prefill_load_k': 0.44, 'idle_frac': -0.555, 'num_workers_div20': -0.049, 'rel_active_requests': 0.113, 'isl_over_capacity': 0.182, 'decode_cost_k': 0.965}
