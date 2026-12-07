# Throughput search: synthetic_trace.jsonl

Deterministic closed-loop replay, steady-state tokens/s. Train requests 0–1400 on ['20x10']; test requests 1400–2000 on ['20P/10D, 1M KV', '20P/10D, 16M KV', '10P/10D, 1M KV', '10P/10D, 16M KV', '24P/6D, 1M KV', '24P/6D, 16M KV']; in-flight counts [128, 256, 512, 768].

Training objective (steady tok/s relative to kv_default, mean over 8 conditions): CEM 1.028, tuned Dynamo default 1.015 (`default_c4_l1`), two_tier 1.008. CEM searched all weights of an MLP with hidden [8]; 20 iterations x 48 candidates, seed 0.

## Summary: mean steady tok/s change vs kv_default per topology

| topology | seen in training | kv_default | two_tier | tuned_default | init_model | current_best_v4 | previous_v2 | cem_throughput | best learned vs best baseline |
|---|---|---|---|---|---|---|---|---|---|
| 20P/10D, 1M KV | yes | +nan% | +nan% | +nan% | +nan% | +nan% | +nan% | +nan% | +nan% |
| 20P/10D, 16M KV | yes | +nan% | +nan% | +nan% | +nan% | +nan% | +nan% | +nan% | +nan% |
| 10P/10D, 1M KV | no | +nan% | +nan% | +nan% | +nan% | +nan% | +nan% | +nan% | +nan% |
| 10P/10D, 16M KV | no | +nan% | +nan% | +nan% | +nan% | +nan% | +nan% | +nan% | +nan% |
| 24P/6D, 1M KV | no | +nan% | +nan% | +nan% | +nan% | +nan% | +nan% | +nan% | +nan% |
| 24P/6D, 16M KV | no | +nan% | +nan% | +nan% | +nan% | +nan% | +nan% | +nan% | +nan% |

## Summary: mean p50 TTFT change vs kv_default per topology (negative is better)

| topology | kv_default | two_tier | tuned_default | init_model | current_best_v4 | previous_v2 | cem_throughput |
|---|---|---|---|---|---|---|---|
| 20P/10D, 1M KV | +0.0% | -8.5% | -5.8% | +5.7% | -2.5% | +5.1% | -4.3% |
| 20P/10D, 16M KV | +0.0% | -7.6% | -5.1% | +5.3% | -2.9% | +3.7% | -5.5% |
| 10P/10D, 1M KV | +0.0% | -5.2% | -2.7% | +8.5% | -2.3% | +9.3% | -4.3% |
| 10P/10D, 16M KV | +0.0% | -4.0% | -2.5% | +8.8% | -2.1% | +8.3% | -3.3% |
| 24P/6D, 1M KV | +0.0% | +0.4% | -2.0% | +4.0% | -2.1% | +4.1% | +0.9% |
| 24P/6D, 16M KV | +0.0% | -0.1% | -3.1% | +2.7% | -4.0% | +1.6% | -2.2% |

## Summary: mean mean TTFT change vs kv_default per topology (negative is better)

| topology | kv_default | two_tier | tuned_default | init_model | current_best_v4 | previous_v2 | cem_throughput |
|---|---|---|---|---|---|---|---|
| 20P/10D, 1M KV | +0.0% | +1.6% | -2.1% | +14.2% | -0.5% | +13.3% | -0.8% |
| 20P/10D, 16M KV | +0.0% | +1.3% | -3.2% | +12.0% | -2.8% | +11.9% | -2.7% |
| 10P/10D, 1M KV | +0.0% | -1.9% | -2.3% | +14.1% | -1.4% | +14.0% | -3.3% |
| 10P/10D, 16M KV | +0.0% | -0.6% | -1.8% | +14.6% | -1.4% | +13.7% | -2.7% |
| 24P/6D, 1M KV | +0.0% | +2.9% | -0.8% | +11.7% | -0.3% | +11.8% | -0.7% |
| 24P/6D, 16M KV | +0.0% | +3.0% | -1.7% | +10.6% | -1.2% | +10.4% | -1.5% |

## Summary: mean p90 TTFT change vs kv_default per topology (negative is better)

| topology | kv_default | two_tier | tuned_default | init_model | current_best_v4 | previous_v2 | cem_throughput |
|---|---|---|---|---|---|---|---|
| 20P/10D, 1M KV | +0.0% | +10.4% | -0.2% | +34.7% | +1.5% | +32.6% | +1.8% |
| 20P/10D, 16M KV | +0.0% | +14.8% | -1.0% | +33.8% | +0.3% | +35.3% | +1.3% |
| 10P/10D, 1M KV | +0.0% | +8.1% | -0.2% | +28.6% | -0.1% | +28.2% | -1.9% |
| 10P/10D, 16M KV | +0.0% | +9.7% | -0.5% | +30.7% | +0.1% | +32.1% | -1.1% |
| 24P/6D, 1M KV | +0.0% | +8.6% | -0.6% | +28.9% | +1.0% | +29.7% | +0.6% |
| 24P/6D, 16M KV | +0.0% | +10.4% | -0.7% | +27.8% | +0.7% | +27.7% | +0.5% |

## Summary: mean p99 TTFT change vs kv_default per topology (negative is better)

| topology | kv_default | two_tier | tuned_default | init_model | current_best_v4 | previous_v2 | cem_throughput |
|---|---|---|---|---|---|---|---|
| 20P/10D, 1M KV | +0.0% | +31.5% | -0.3% | +37.9% | +0.5% | +37.5% | +1.3% |
| 20P/10D, 16M KV | +0.0% | +34.1% | -0.0% | +38.3% | +1.0% | +38.4% | +1.8% |
| 10P/10D, 1M KV | +0.0% | +20.4% | -0.1% | +32.8% | +2.0% | +33.0% | +0.2% |
| 10P/10D, 16M KV | +0.0% | +19.4% | -0.0% | +32.3% | +1.1% | +32.4% | +0.0% |
| 24P/6D, 1M KV | +0.0% | +21.0% | -0.2% | +31.1% | -0.7% | +32.7% | +0.7% |
| 24P/6D, 16M KV | +0.0% | +24.2% | +0.0% | +32.1% | -1.2% | +32.2% | +2.3% |

## Summary: mean prefix reuse and worker-share CV per topology

| topology | kv_default | two_tier | tuned_default | init_model | current_best_v4 | previous_v2 | cem_throughput |
|---|---|---|---|---|---|---|---|
| 20P/10D, 1M KV | 0.06 / 0.22 | 0.07 / 0.14 | 0.09 / 0.23 | 0.08 / 0.89 | 0.08 / 0.12 | 0.09 / 0.88 | 0.08 / 0.15 |
| 20P/10D, 16M KV | 0.06 / 0.21 | 0.07 / 0.13 | 0.08 / 0.24 | 0.08 / 0.91 | 0.08 / 0.12 | 0.08 / 0.89 | 0.08 / 0.13 |
| 10P/10D, 1M KV | 0.06 / 0.16 | 0.08 / 0.09 | 0.08 / 0.16 | 0.08 / 0.92 | 0.08 / 0.08 | 0.08 / 0.92 | 0.09 / 0.12 |
| 10P/10D, 16M KV | 0.06 / 0.14 | 0.08 / 0.06 | 0.07 / 0.15 | 0.08 / 0.95 | 0.08 / 0.09 | 0.08 / 0.93 | 0.09 / 0.12 |
| 24P/6D, 1M KV | 0.06 / 0.19 | 0.09 / 0.17 | 0.09 / 0.20 | 0.10 / 0.87 | 0.09 / 0.20 | 0.10 / 0.87 | 0.09 / 0.23 |
| 24P/6D, 16M KV | 0.06 / 0.21 | 0.08 / 0.12 | 0.07 / 0.19 | 0.09 / 0.79 | 0.08 / 0.15 | 0.09 / 0.79 | 0.08 / 0.18 |

## 20P/10D, 1M KV: steady k tok/s (change vs kv_default)

| policy | c=128 | c=256 | c=512 | c=768 |
|---|---|---|---|---|
| kv_default | 914 (+0.0%) | 964 (+0.0%) | 692 (+0.0%) | nan (+nan%) |
| two_tier | 941 (+2.9%) | 972 (+0.8%) | 716 (+3.5%) | nan (+nan%) |
| tuned_default | 932 (+1.9%) | 999 (+3.7%) | 697 (+0.8%) | nan (+nan%) |
| init_model | 926 (+1.3%) | 1005 (+4.3%) | 687 (-0.7%) | nan (+nan%) |
| current_best_v4 | 941 (+2.9%) | 969 (+0.5%) | 698 (+0.9%) | nan (+nan%) |
| previous_v2 | 936 (+2.3%) | 1010 (+4.8%) | 676 (-2.3%) | nan (+nan%) |
| cem_throughput | 943 (+3.1%) | 968 (+0.5%) | 699 (+1.0%) | nan (+nan%) |

## 20P/10D, 16M KV: steady k tok/s (change vs kv_default)

| policy | c=128 | c=256 | c=512 | c=768 |
|---|---|---|---|---|
| kv_default | 1043 (+0.0%) | 1019 (+0.0%) | 704 (+0.0%) | nan (+nan%) |
| two_tier | 1072 (+2.8%) | 1005 (-1.4%) | 767 (+8.9%) | nan (+nan%) |
| tuned_default | 1124 (+7.8%) | 1022 (+0.3%) | 704 (+0.0%) | nan (+nan%) |
| init_model | 1137 (+9.0%) | 1036 (+1.6%) | 699 (-0.7%) | nan (+nan%) |
| current_best_v4 | 1135 (+8.9%) | 1009 (-1.0%) | 744 (+5.7%) | nan (+nan%) |
| previous_v2 | 1133 (+8.6%) | 1061 (+4.0%) | 700 (-0.6%) | nan (+nan%) |
| cem_throughput | 1127 (+8.1%) | 999 (-2.0%) | 730 (+3.6%) | nan (+nan%) |

## 10P/10D, 1M KV: steady k tok/s (change vs kv_default)

| policy | c=128 | c=256 | c=512 | c=768 |
|---|---|---|---|---|
| kv_default | 542 (+0.0%) | 511 (+0.0%) | 422 (+0.0%) | nan (+nan%) |
| two_tier | 556 (+2.6%) | 519 (+1.6%) | 430 (+1.9%) | nan (+nan%) |
| tuned_default | 567 (+4.7%) | 530 (+3.8%) | 421 (-0.2%) | nan (+nan%) |
| init_model | 556 (+2.6%) | 525 (+2.7%) | 402 (-4.7%) | nan (+nan%) |
| current_best_v4 | 556 (+2.7%) | 531 (+3.8%) | 411 (-2.6%) | nan (+nan%) |
| previous_v2 | 545 (+0.7%) | 533 (+4.2%) | 402 (-4.6%) | nan (+nan%) |
| cem_throughput | 577 (+6.6%) | 515 (+0.8%) | 396 (-6.1%) | nan (+nan%) |

## 10P/10D, 16M KV: steady k tok/s (change vs kv_default)

| policy | c=128 | c=256 | c=512 | c=768 |
|---|---|---|---|---|
| kv_default | 548 (+0.0%) | 523 (+0.0%) | 437 (+0.0%) | nan (+nan%) |
| two_tier | 556 (+1.4%) | 530 (+1.3%) | 429 (-1.9%) | nan (+nan%) |
| tuned_default | 571 (+4.2%) | 524 (+0.2%) | 437 (-0.2%) | nan (+nan%) |
| init_model | 559 (+1.9%) | 524 (+0.1%) | 406 (-7.0%) | nan (+nan%) |
| current_best_v4 | 566 (+3.3%) | 533 (+1.9%) | 418 (-4.4%) | nan (+nan%) |
| previous_v2 | 568 (+3.6%) | 523 (-0.1%) | 406 (-7.0%) | nan (+nan%) |
| cem_throughput | 569 (+3.9%) | 497 (-4.9%) | 419 (-4.2%) | nan (+nan%) |

## 24P/6D, 1M KV: steady k tok/s (change vs kv_default)

| policy | c=128 | c=256 | c=512 | c=768 |
|---|---|---|---|---|
| kv_default | 790 (+0.0%) | 1084 (+0.0%) | 780 (+0.0%) | nan (+nan%) |
| two_tier | 797 (+0.9%) | 1061 (-2.1%) | 776 (-0.6%) | nan (+nan%) |
| tuned_default | 783 (-0.9%) | 1089 (+0.5%) | 769 (-1.5%) | nan (+nan%) |
| init_model | 787 (-0.3%) | 1127 (+3.9%) | 786 (+0.7%) | nan (+nan%) |
| current_best_v4 | 809 (+2.4%) | 1131 (+4.3%) | 774 (-0.9%) | nan (+nan%) |
| previous_v2 | 787 (-0.4%) | 1113 (+2.7%) | 787 (+0.9%) | nan (+nan%) |
| cem_throughput | 805 (+1.9%) | 1124 (+3.6%) | 777 (-0.5%) | nan (+nan%) |

## 24P/6D, 16M KV: steady k tok/s (change vs kv_default)

| policy | c=128 | c=256 | c=512 | c=768 |
|---|---|---|---|---|
| kv_default | 1206 (+0.0%) | 1165 (+0.0%) | 801 (+0.0%) | nan (+nan%) |
| two_tier | 1207 (+0.1%) | 1207 (+3.7%) | 848 (+5.8%) | nan (+nan%) |
| tuned_default | 1261 (+4.5%) | 1194 (+2.5%) | 800 (-0.2%) | nan (+nan%) |
| init_model | 1244 (+3.1%) | 1224 (+5.1%) | 851 (+6.2%) | nan (+nan%) |
| current_best_v4 | 1262 (+4.6%) | 1230 (+5.6%) | 788 (-1.7%) | nan (+nan%) |
| previous_v2 | 1265 (+4.9%) | 1213 (+4.1%) | 851 (+6.3%) | nan (+nan%) |
| cem_throughput | 1243 (+3.1%) | 1209 (+3.8%) | 798 (-0.4%) | nan (+nan%) |

## CEM progress (training objective)

| iter | best | elite mean | candidate mean |
|---|---|---|---|
| 0 | 0.994 | 0.994 | 0.994 |
| 1 | 1.025 | 1.021 | 0.009 |
| 2 | 1.025 | 1.018 | 0.382 |
| 3 | 1.026 | 1.022 | 0.999 |
| 4 | 1.026 | 1.022 | 1.016 |
| 5 | 1.026 | 1.020 | 1.014 |
| 6 | 1.026 | 1.021 | 1.015 |
| 7 | 1.026 | 1.022 | 1.016 |
| 8 | 1.026 | 1.021 | 1.017 |
| 9 | 1.026 | 1.021 | 1.016 |
| 10 | 1.026 | 1.021 | 1.016 |
| 11 | 1.026 | 1.021 | 1.016 |
| 12 | 1.026 | 1.022 | 1.016 |
| 13 | 1.026 | 1.021 | 1.016 |
| 14 | 1.026 | 1.021 | 1.017 |
| 15 | 1.026 | 1.021 | 1.016 |
| 16 | 1.026 | 1.023 | 1.017 |
| 17 | 1.028 | 1.024 | 1.017 |
| 18 | 1.028 | 1.024 | 1.018 |
| 19 | 1.028 | 1.022 | 1.017 |
| 20 | 1.028 | 1.023 | 1.018 |

Wall time 349 s.