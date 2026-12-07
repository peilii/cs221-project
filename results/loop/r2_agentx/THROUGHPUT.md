# Throughput search: train_sessions.jsonl

Deterministic closed-loop replay, steady-state tokens/s. Train requests 0–2000 on ['20x10']; test requests 2000–3993 on ['20P/10D, 16M KV']; in-flight counts [256, 512, 1024].

Training objective (steady tok/s relative to kv_default, mean over 3 conditions): CEM 1.001, tuned Dynamo default 1.016 (`default_c4_l0.5`), two_tier 0.940. CEM searched all weights of an MLP with hidden [8]; 10 iterations x 24 candidates, seed 0.

## Summary: mean steady tok/s change vs kv_default per topology

| topology | seen in training | kv_default | two_tier | tuned_default | init_model | previous_v2 | balanced_v4 | cem_throughput | best learned vs best baseline |
|---|---|---|---|---|---|---|---|---|---|
| 20P/10D, 16M KV | yes | +0.0% | -0.4% | -0.1% | +0.0% | +0.4% | +0.1% | +0.3% | +0.4% |

## Summary: mean p50 TTFT change vs kv_default per topology (negative is better)

| topology | kv_default | two_tier | tuned_default | init_model | previous_v2 | balanced_v4 | cem_throughput |
|---|---|---|---|---|---|---|---|
| 20P/10D, 16M KV | +0.0% | +6.6% | +0.2% | +4.5% | +5.3% | +4.7% | +3.6% |

## Summary: mean mean TTFT change vs kv_default per topology (negative is better)

| topology | kv_default | two_tier | tuned_default | init_model | previous_v2 | balanced_v4 | cem_throughput |
|---|---|---|---|---|---|---|---|
| 20P/10D, 16M KV | +0.0% | +69.4% | -10.9% | +14.2% | +16.1% | +12.6% | +6.0% |

## Summary: mean p90 TTFT change vs kv_default per topology (negative is better)

| topology | kv_default | two_tier | tuned_default | init_model | previous_v2 | balanced_v4 | cem_throughput |
|---|---|---|---|---|---|---|---|
| 20P/10D, 16M KV | +0.0% | +68.6% | -15.6% | +27.4% | +28.4% | +25.1% | +27.5% |

## Summary: mean p99 TTFT change vs kv_default per topology (negative is better)

| topology | kv_default | two_tier | tuned_default | init_model | previous_v2 | balanced_v4 | cem_throughput |
|---|---|---|---|---|---|---|---|
| 20P/10D, 16M KV | +0.0% | +99.6% | -15.3% | +8.9% | +10.7% | +1.7% | -2.3% |

## Summary: mean prefix reuse and worker-share CV per topology

| topology | kv_default | two_tier | tuned_default | init_model | previous_v2 | balanced_v4 | cem_throughput |
|---|---|---|---|---|---|---|---|
| 20P/10D, 16M KV | 0.94 / 0.23 | 0.95 / 0.99 | 0.95 / 0.23 | 0.96 / 0.95 | 0.96 / 1.00 | 0.96 / 0.94 | 0.95 / 0.90 |

## 20P/10D, 16M KV: steady k tok/s (change vs kv_default)

| policy | c=256 | c=512 | c=1024 |
|---|---|---|---|
| kv_default | 769 (+0.0%) | 1304 (+0.0%) | 2187 (+0.0%) |
| two_tier | 771 (+0.2%) | 1306 (+0.2%) | 2155 (-1.4%) |
| tuned_default | 768 (-0.2%) | 1299 (-0.4%) | 2193 (+0.3%) |
| init_model | 762 (-0.9%) | 1312 (+0.6%) | 2194 (+0.4%) |
| previous_v2 | 776 (+0.8%) | 1306 (+0.2%) | 2191 (+0.2%) |
| balanced_v4 | 766 (-0.5%) | 1309 (+0.4%) | 2193 (+0.3%) |
| cem_throughput | 771 (+0.2%) | 1309 (+0.4%) | 2193 (+0.3%) |

## CEM progress (training objective)

| iter | best | elite mean | candidate mean |
|---|---|---|---|
| 0 | 0.991 | 0.991 | 0.991 |
| 1 | 0.993 | 0.992 | 0.980 |
| 2 | 1.001 | 0.996 | 0.892 |
| 3 | 1.001 | 0.994 | 0.983 |
| 4 | 1.001 | 0.993 | 0.898 |
| 5 | 1.001 | 0.989 | 0.977 |
| 6 | 1.001 | 0.994 | 0.980 |
| 7 | 1.001 | 0.991 | 0.980 |
| 8 | 1.001 | 0.996 | 0.980 |
| 9 | 1.001 | 0.991 | 0.980 |
| 10 | 1.001 | 0.995 | 0.982 |

Wall time 2688 s.