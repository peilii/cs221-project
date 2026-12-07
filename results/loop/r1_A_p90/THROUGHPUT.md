# Throughput search: synthetic_trace.jsonl

Deterministic closed-loop replay, steady-state tokens/s. Train requests 0–1400 on ['20x10']; test requests 1400–2000 on ['20P/10D, 1M KV', '20P/10D, 16M KV', '10P/10D, 1M KV', '10P/10D, 16M KV', '24P/6D, 1M KV', '24P/6D, 16M KV']; in-flight counts [128, 256, 512, 768].

Training objective (steady tok/s relative to kv_default, mean over 8 conditions): CEM 1.031, tuned Dynamo default 1.016 (`default_c4_l0.5`), two_tier 1.013. CEM searched all weights of an MLP with hidden [8]; 20 iterations x 48 candidates, seed 0.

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
| 20P/10D, 1M KV | +0.0% | -8.4% | -5.1% | +5.2% | -2.5% | +5.9% | -6.7% |
| 20P/10D, 16M KV | +0.0% | -7.9% | -6.2% | +4.7% | -3.4% | +3.1% | -8.1% |
| 10P/10D, 1M KV | +0.0% | -4.7% | -2.2% | +9.1% | -2.8% | +9.4% | -3.1% |
| 10P/10D, 16M KV | +0.0% | -3.8% | -1.9% | +7.9% | -2.0% | +8.2% | -1.9% |
| 24P/6D, 1M KV | +0.0% | +0.8% | -2.9% | +4.0% | -0.8% | +3.8% | -6.9% |
| 24P/6D, 16M KV | +0.0% | -1.6% | -3.8% | +1.7% | -3.8% | +1.6% | -8.3% |

## Summary: mean mean TTFT change vs kv_default per topology (negative is better)

| topology | kv_default | two_tier | tuned_default | init_model | current_best_v4 | previous_v2 | cem_throughput |
|---|---|---|---|---|---|---|---|
| 20P/10D, 1M KV | +0.0% | +1.6% | -1.4% | +13.8% | -0.9% | +14.1% | -3.6% |
| 20P/10D, 16M KV | +0.0% | +1.2% | -3.5% | +11.6% | -2.6% | +11.9% | -5.5% |
| 10P/10D, 1M KV | +0.0% | -0.6% | -1.7% | +14.6% | -1.3% | +14.6% | -3.2% |
| 10P/10D, 16M KV | +0.0% | -0.9% | -1.7% | +14.3% | -1.2% | +13.9% | -2.8% |
| 24P/6D, 1M KV | +0.0% | +2.8% | -1.3% | +11.6% | -0.3% | +11.7% | -5.1% |
| 24P/6D, 16M KV | +0.0% | +2.5% | -2.0% | +10.4% | -1.0% | +10.5% | -4.9% |

## Summary: mean p90 TTFT change vs kv_default per topology (negative is better)

| topology | kv_default | two_tier | tuned_default | init_model | current_best_v4 | previous_v2 | cem_throughput |
|---|---|---|---|---|---|---|---|
| 20P/10D, 1M KV | +0.0% | +10.1% | +0.7% | +33.9% | +1.3% | +33.9% | -1.2% |
| 20P/10D, 16M KV | +0.0% | +14.3% | -1.0% | +33.3% | +0.5% | +35.0% | -1.4% |
| 10P/10D, 1M KV | +0.0% | +8.6% | -0.4% | +29.0% | +0.2% | +28.2% | -1.6% |
| 10P/10D, 16M KV | +0.0% | +9.7% | -0.8% | +30.7% | +0.3% | +30.9% | -1.2% |
| 24P/6D, 1M KV | +0.0% | +8.3% | -0.4% | +29.1% | +1.4% | +30.0% | -0.8% |
| 24P/6D, 16M KV | +0.0% | +10.4% | -0.5% | +27.7% | +0.8% | +27.8% | +0.7% |

## Summary: mean p99 TTFT change vs kv_default per topology (negative is better)

| topology | kv_default | two_tier | tuned_default | init_model | current_best_v4 | previous_v2 | cem_throughput |
|---|---|---|---|---|---|---|---|
| 20P/10D, 1M KV | +0.0% | +31.7% | -0.4% | +38.2% | +1.0% | +37.7% | +7.5% |
| 20P/10D, 16M KV | +0.0% | +34.0% | +0.0% | +37.7% | +0.5% | +38.3% | +9.4% |
| 10P/10D, 1M KV | +0.0% | +22.7% | +0.5% | +33.6% | +1.7% | +33.0% | +3.0% |
| 10P/10D, 16M KV | +0.0% | +20.7% | -0.2% | +32.2% | +1.2% | +32.2% | +1.0% |
| 24P/6D, 1M KV | +0.0% | +21.1% | -0.2% | +32.8% | -0.7% | +31.1% | +9.1% |
| 24P/6D, 16M KV | +0.0% | +24.1% | -0.0% | +32.1% | -0.2% | +32.6% | +8.9% |

## Summary: mean prefix reuse and worker-share CV per topology

| topology | kv_default | two_tier | tuned_default | init_model | current_best_v4 | previous_v2 | cem_throughput |
|---|---|---|---|---|---|---|---|
| 20P/10D, 1M KV | 0.06 / 0.22 | 0.08 / 0.15 | 0.08 / 0.23 | 0.09 / 0.89 | 0.09 / 0.12 | 0.09 / 0.88 | 0.08 / 0.31 |
| 20P/10D, 16M KV | 0.06 / 0.21 | 0.07 / 0.12 | 0.08 / 0.23 | 0.08 / 0.89 | 0.08 / 0.10 | 0.08 / 0.91 | 0.08 / 0.32 |
| 10P/10D, 1M KV | 0.06 / 0.16 | 0.08 / 0.08 | 0.07 / 0.15 | 0.08 / 0.94 | 0.08 / 0.08 | 0.08 / 0.93 | 0.08 / 0.14 |
| 10P/10D, 16M KV | 0.06 / 0.14 | 0.08 / 0.06 | 0.07 / 0.16 | 0.08 / 0.95 | 0.08 / 0.08 | 0.08 / 0.93 | 0.08 / 0.14 |
| 24P/6D, 1M KV | 0.06 / 0.19 | 0.09 / 0.18 | 0.09 / 0.20 | 0.10 / 0.87 | 0.09 / 0.20 | 0.10 / 0.87 | 0.09 / 0.42 |
| 24P/6D, 16M KV | 0.06 / 0.21 | 0.08 / 0.12 | 0.08 / 0.18 | 0.09 / 0.79 | 0.08 / 0.14 | 0.09 / 0.79 | 0.08 / 0.36 |

## 20P/10D, 1M KV: steady k tok/s (change vs kv_default)

| policy | c=128 | c=256 | c=512 | c=768 |
|---|---|---|---|---|
| kv_default | 914 (+0.0%) | 964 (+0.0%) | 692 (+0.0%) | nan (+nan%) |
| two_tier | 950 (+4.0%) | 978 (+1.5%) | 734 (+6.1%) | nan (+nan%) |
| tuned_default | 931 (+1.8%) | 998 (+3.6%) | 700 (+1.2%) | nan (+nan%) |
| init_model | 921 (+0.7%) | 1015 (+5.4%) | 686 (-0.8%) | nan (+nan%) |
| current_best_v4 | 944 (+3.3%) | 996 (+3.4%) | 720 (+4.2%) | nan (+nan%) |
| previous_v2 | 924 (+1.0%) | 970 (+0.7%) | 690 (-0.3%) | nan (+nan%) |
| cem_throughput | 949 (+3.8%) | 981 (+1.8%) | 645 (-6.7%) | nan (+nan%) |

## 20P/10D, 16M KV: steady k tok/s (change vs kv_default)

| policy | c=128 | c=256 | c=512 | c=768 |
|---|---|---|---|---|
| kv_default | 1043 (+0.0%) | 1019 (+0.0%) | 704 (+0.0%) | nan (+nan%) |
| two_tier | 1109 (+6.4%) | 974 (-4.5%) | 767 (+8.9%) | nan (+nan%) |
| tuned_default | 1141 (+9.4%) | 1019 (+0.0%) | 704 (-0.1%) | nan (+nan%) |
| init_model | 1145 (+9.8%) | 1023 (+0.4%) | 701 (-0.5%) | nan (+nan%) |
| current_best_v4 | 1140 (+9.3%) | 1013 (-0.6%) | 745 (+5.8%) | nan (+nan%) |
| previous_v2 | 1123 (+7.7%) | 1042 (+2.2%) | 701 (-0.5%) | nan (+nan%) |
| cem_throughput | 1132 (+8.5%) | 1001 (-1.8%) | 702 (-0.2%) | nan (+nan%) |

## 10P/10D, 1M KV: steady k tok/s (change vs kv_default)

| policy | c=128 | c=256 | c=512 | c=768 |
|---|---|---|---|---|
| kv_default | 542 (+0.0%) | 511 (+0.0%) | 422 (+0.0%) | nan (+nan%) |
| two_tier | 568 (+4.8%) | 519 (+1.6%) | 419 (-0.8%) | nan (+nan%) |
| tuned_default | 555 (+2.5%) | 531 (+3.9%) | 420 (-0.5%) | nan (+nan%) |
| init_model | 559 (+3.2%) | 516 (+1.0%) | 403 (-4.5%) | nan (+nan%) |
| current_best_v4 | 559 (+3.1%) | 515 (+0.8%) | 411 (-2.5%) | nan (+nan%) |
| previous_v2 | 542 (+0.1%) | 527 (+3.1%) | 403 (-4.5%) | nan (+nan%) |
| cem_throughput | 576 (+6.3%) | 530 (+3.6%) | 389 (-7.9%) | nan (+nan%) |

## 10P/10D, 16M KV: steady k tok/s (change vs kv_default)

| policy | c=128 | c=256 | c=512 | c=768 |
|---|---|---|---|---|
| kv_default | 548 (+0.0%) | 523 (+0.0%) | 437 (+0.0%) | nan (+nan%) |
| two_tier | 556 (+1.4%) | 527 (+0.7%) | 429 (-1.9%) | nan (+nan%) |
| tuned_default | 567 (+3.5%) | 522 (-0.1%) | 437 (-0.1%) | nan (+nan%) |
| init_model | 565 (+3.0%) | 524 (+0.1%) | 406 (-7.2%) | nan (+nan%) |
| current_best_v4 | 560 (+2.1%) | 533 (+2.0%) | 417 (-4.5%) | nan (+nan%) |
| previous_v2 | 567 (+3.4%) | 516 (-1.3%) | 407 (-7.0%) | nan (+nan%) |
| cem_throughput | 569 (+3.9%) | 530 (+1.4%) | 409 (-6.5%) | nan (+nan%) |

## 24P/6D, 1M KV: steady k tok/s (change vs kv_default)

| policy | c=128 | c=256 | c=512 | c=768 |
|---|---|---|---|---|
| kv_default | 790 (+0.0%) | 1084 (+0.0%) | 780 (+0.0%) | nan (+nan%) |
| two_tier | 810 (+2.6%) | 1088 (+0.4%) | 768 (-1.5%) | nan (+nan%) |
| tuned_default | 800 (+1.3%) | 1097 (+1.2%) | 764 (-2.1%) | nan (+nan%) |
| init_model | 807 (+2.2%) | 1132 (+4.4%) | 771 (-1.2%) | nan (+nan%) |
| current_best_v4 | 804 (+1.8%) | 1109 (+2.3%) | 767 (-1.7%) | nan (+nan%) |
| previous_v2 | 803 (+1.6%) | 1107 (+2.1%) | 786 (+0.7%) | nan (+nan%) |
| cem_throughput | 802 (+1.5%) | 1128 (+4.1%) | 743 (-4.8%) | nan (+nan%) |

## 24P/6D, 16M KV: steady k tok/s (change vs kv_default)

| policy | c=128 | c=256 | c=512 | c=768 |
|---|---|---|---|---|
| kv_default | 1206 (+0.0%) | 1165 (+0.0%) | 801 (+0.0%) | nan (+nan%) |
| two_tier | 1214 (+0.7%) | 1204 (+3.4%) | 848 (+5.9%) | nan (+nan%) |
| tuned_default | 1252 (+3.8%) | 1193 (+2.4%) | 798 (-0.4%) | nan (+nan%) |
| init_model | 1269 (+5.2%) | 1212 (+4.1%) | 828 (+3.3%) | nan (+nan%) |
| current_best_v4 | 1272 (+5.5%) | 1219 (+4.7%) | 794 (-0.9%) | nan (+nan%) |
| previous_v2 | 1264 (+4.8%) | 1214 (+4.3%) | 832 (+3.8%) | nan (+nan%) |
| cem_throughput | 1289 (+6.9%) | 1147 (-1.5%) | 795 (-0.7%) | nan (+nan%) |

## CEM progress (training objective)

| iter | best | elite mean | candidate mean |
|---|---|---|---|
| 0 | 0.992 | 0.992 | 0.992 |
| 1 | 1.024 | 1.020 | 0.500 |
| 2 | 1.025 | 1.022 | 0.967 |
| 3 | 1.028 | 1.022 | 1.013 |
| 4 | 1.028 | 1.024 | 1.014 |
| 5 | 1.028 | 1.021 | 1.015 |
| 6 | 1.028 | 1.022 | 1.013 |
| 7 | 1.028 | 1.022 | 1.016 |
| 8 | 1.028 | 1.020 | 1.016 |
| 9 | 1.028 | 1.023 | 1.017 |
| 10 | 1.028 | 1.021 | 1.016 |
| 11 | 1.028 | 1.024 | 1.018 |
| 12 | 1.028 | 1.024 | 1.017 |
| 13 | 1.028 | 1.025 | 1.019 |
| 14 | 1.028 | 1.024 | 1.017 |
| 15 | 1.031 | 1.026 | 1.020 |
| 16 | 1.031 | 1.025 | 1.020 |
| 17 | 1.031 | 1.027 | 1.021 |
| 18 | 1.031 | 1.027 | 1.020 |
| 19 | 1.031 | 1.028 | 1.021 |
| 20 | 1.031 | 1.026 | 1.020 |

Wall time 349 s.