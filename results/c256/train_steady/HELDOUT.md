# Held-out AgentX sessions, 256 sessions, 20P/10D, seeds [0, 1, 2, 3, 4, 5]

Steady state = arrivals at 300 s or later; `all_*` = every request. Change vs Dynamo's built-in KV router per seed, averaged (min..max).

| policy | req_s | mean | p50 | p90 | p99 | all_mean | all_p90 | reuse | share CV |
|---|---|---|---|---|---|---|---|---|---|
| kv_default | +0.0% (+0.0..+0.0) | +0.0% (+0.0..+0.0) | +0.0% (+0.0..+0.0) | +0.0% (+0.0..+0.0) | +0.0% (+0.0..+0.0) | +0.0% (+0.0..+0.0) | +0.0% (+0.0..+0.0) | 0.954 | 0.32 |
| default_equivalent | +0.1% (-0.1..+0.3) | +1.4% (-2.7..+3.7) | +0.3% (-0.7..+1.7) | +3.1% (-1.7..+5.9) | -0.8% (-3.9..+1.6) | +0.6% (-3.1..+2.4) | +1.9% (-3.6..+4.4) | 0.954 | 0.29 |
| trained_best | -0.0% (-0.2..+0.1) | +0.9% (-5.0..+3.4) | +0.5% (-0.3..+1.4) | +2.6% (-4.8..+5.6) | -0.6% (-6.7..+9.1) | -0.1% (-5.1..+2.2) | +0.8% (-7.2..+5.1) | 0.957 | 0.29 |

kv_default absolute (mean over seeds): req_s 6.83, mean 158.60, p50 61.96, p90 302.59, p99 1595.77, all_mean 154.13, all_p90 294.50
