# kvroute run: train

Topology 18P/12D mocker; trace `toolagent_trace.jsonl`; train requests 0-8000, test requests 12000-20000; collection speed 20x; 4 collection rounds.

## Held-out comparison

| speed | policy | mean TTFT ms | p50 | p90 | p99 | total tok/s | prefix reuse | max worker share | share CV | mean TTFT vs kv_default |
|---|---|---|---|---|---|---|---|---|---|---|
| 16x | learned_r3 | 161 | 96 | 301 | 1000 | 716829 | 0.523 | 0.081 | 0.32 | -3.3% |
| 16x | learned_r2 | 163 | 100 | 303 | 1006 | 693817 | 0.517 | 0.100 | 0.44 | -1.9% |
| 16x | heuristic | 166 | 101 | 312 | 1003 | 706159 | 0.502 | 0.092 | 0.44 | -0.3% |
| 16x | kv_default | 166 | 100 | 309 | 996 | 727542 | 0.503 | 0.085 | 0.32 | +0.0% |
| 16x | learned_r4 | 176 | 125 | 303 | 1006 | 704854 | 0.520 | 0.100 | 0.37 | +5.7% |
| 16x | learned_r1 | 177 | 124 | 304 | 1013 | 729539 | 0.520 | 0.080 | 0.35 | +6.8% |
| 16x | two_tier | 200 | 103 | 434 | 1518 | 708176 | 0.533 | 0.148 | 0.73 | +20.6% |
| 16x | least_loaded | 281 | 171 | 609 | 1874 | 694743 | 0.377 | 0.060 | 0.06 | +69.1% |
| 16x | round_robin | 584 | 282 | 1537 | 3399 | 676192 | 0.378 | 0.056 | 0.00 | +251.9% |
| 20x | learned_r3 | 190 | 130 | 356 | 994 | 811974 | 0.516 | 0.082 | 0.32 | -6.8% |
| 20x | learned_r2 | 193 | 137 | 353 | 1022 | 760320 | 0.512 | 0.079 | 0.28 | -5.4% |
| 20x | learned_r4 | 196 | 152 | 351 | 1006 | 826996 | 0.519 | 0.083 | 0.32 | -3.7% |
| 20x | heuristic | 202 | 154 | 367 | 1012 | 780747 | 0.497 | 0.071 | 0.20 | -0.7% |
| 20x | kv_default | 204 | 158 | 375 | 1016 | 802608 | 0.497 | 0.068 | 0.19 | +0.0% |
| 20x | learned_r1 | 206 | 163 | 365 | 1048 | 828940 | 0.513 | 0.068 | 0.21 | +0.9% |
| 20x | two_tier | 247 | 121 | 545 | 1722 | 804281 | 0.535 | 0.088 | 0.34 | +21.3% |
| 20x | least_loaded | 402 | 229 | 896 | 2194 | 781701 | 0.375 | 0.059 | 0.05 | +97.2% |
| 20x | round_robin | 1101 | 637 | 2845 | 5497 | 745537 | 0.378 | 0.056 | 0.00 | +440.2% |
| 24x | learned_r3 | 238 | 198 | 432 | 1059 | 909848 | 0.515 | 0.089 | 0.28 | -13.3% |
| 24x | learned_r2 | 242 | 196 | 453 | 1106 | 872068 | 0.508 | 0.076 | 0.28 | -11.7% |
| 24x | learned_r4 | 247 | 206 | 445 | 1069 | 904293 | 0.513 | 0.075 | 0.22 | -9.9% |
| 24x | learned_r1 | 258 | 209 | 462 | 1075 | 892013 | 0.509 | 0.078 | 0.30 | -5.8% |
| 24x | kv_default | 274 | 216 | 506 | 1126 | 880590 | 0.488 | 0.072 | 0.16 | +0.0% |
| 24x | heuristic | 277 | 220 | 493 | 1087 | 863885 | 0.481 | 0.068 | 0.12 | +0.8% |
| 24x | two_tier | 318 | 181 | 709 | 2096 | 884872 | 0.532 | 0.116 | 0.44 | +15.8% |
| 24x | least_loaded | 859 | 681 | 1805 | 3090 | 891009 | 0.378 | 0.065 | 0.10 | +213.3% |
| 24x | round_robin | 2383 | 1665 | 5220 | 11443 | 839393 | 0.378 | 0.056 | 0.00 | +768.8% |
| 27x | learned_r2 | 381 | 282 | 731 | 1537 | 949391 | 0.507 | 0.072 | 0.17 | -32.3% |
| 27x | learned_r3 | 389 | 308 | 717 | 1639 | 956253 | 0.512 | 0.079 | 0.23 | -30.9% |
| 27x | learned_r4 | 397 | 322 | 733 | 1459 | 979925 | 0.505 | 0.069 | 0.12 | -29.5% |
| 27x | learned_r1 | 466 | 349 | 969 | 1783 | 952101 | 0.509 | 0.106 | 0.38 | -17.4% |
| 27x | two_tier | 489 | 266 | 1153 | 2706 | 874105 | 0.535 | 0.086 | 0.32 | -13.2% |
| 27x | kv_default | 563 | 490 | 1027 | 1743 | 940072 | 0.477 | 0.066 | 0.08 | +0.0% |
| 27x | heuristic | 572 | 506 | 1023 | 1874 | 898716 | 0.478 | 0.066 | 0.11 | +1.5% |
| 27x | least_loaded | 2593 | 2459 | 4852 | 7410 | 883637 | 0.378 | 0.064 | 0.09 | +360.3% |
| 27x | round_robin | 3734 | 3103 | 7085 | 15097 | 884519 | 0.378 | 0.056 | 0.00 | +562.7% |

![compare_16x](compare_16x.png)
![compare_20x](compare_20x.png)
![compare_24x](compare_24x.png)
![compare_27x](compare_27x.png)

## Training

| round | epsilon | samples | val R² | behavior mean TTFT ms |
|---|---|---|---|---|
| 0 | 0.3 | 8000 | 0.823 | 329 |
| 1 | 0.1 | 16000 | 0.787 | 244 |
| 2 | 0.1 | 24000 | 0.785 | 225 |
| 3 | 0.1 | 32000 | 0.792 | 221 |

![training](training_curve.png)

## What the model relies on (permutation importance, MSE increase)

| feature | importance |
|---|---|
| prefill_load_k | 0.4199 |
| isl_k | 0.1215 |
| cached_k | 0.1204 |
| active_requests | 0.0738 |
| hit_ratio | 0.0590 |
| rel_active_requests | 0.0488 |
| uncached_k | 0.0355 |
| rel_prefill_load_k | 0.0323 |
| isl_over_capacity | 0.0284 |
| mean_prefill_load_k | 0.0088 |
| idle_frac | 0.0080 |
| busy | 0.0055 |
| cache_gap_k | 0.0040 |
| num_workers_div20 | 0.0000 |
| decode_cost_k | 0.0000 |

## Sample decisions of the final policy (test trace)

request `00000000-0000-0000-0000-000000000005` (ISL 2.7k tokens)

| rank | worker | predicted log TTFT | cached_k | uncached_k | prefill_load_k | active_requests |
|---|---|---|---|---|---|---|
| 1 | 7 | 4.728 | 0.00 | 2.70 | 0.00 | 0.00 |
| 2 | 5 | 4.728 | 0.00 | 2.70 | 0.00 | 0.00 |
| 3 | 12 | 4.728 | 0.00 | 2.70 | 0.00 | 0.00 |

Best-cached worker 17: cached 0.51k, queued prefill 0.65k, predicted 4.755.

request `00000000-0000-0000-0000-000000000b38` (ISL 4.1k tokens)

| rank | worker | predicted log TTFT | cached_k | uncached_k | prefill_load_k | active_requests |
|---|---|---|---|---|---|---|
| 1 | 9 (chosen) | 5.339 | 2.56 | 1.58 | 9.71 | 6.00 |
| 2 | 3 | 5.386 | 2.56 | 1.58 | 10.96 | 7.00 |
| 3 | 2 | 5.459 | 2.56 | 1.58 | 12.82 | 7.00 |

Best-cached worker 11: cached 3.07k, queued prefill 44.84k, predicted 6.167.

request `00000000-0000-0000-0000-0000000015e7` (ISL 9.6k tokens)

| rank | worker | predicted log TTFT | cached_k | uncached_k | prefill_load_k | active_requests |
|---|---|---|---|---|---|---|
| 1 | 2 (chosen) | 4.929 | 6.14 | 3.45 | 0.80 | 2.00 |
| 2 | 1 | 4.943 | 6.14 | 3.45 | 0.00 | 0.00 |
| 3 | 3 | 4.952 | 6.14 | 3.45 | 1.30 | 1.00 |

Best-cached worker 5: cached 7.68k, queued prefill 55.15k, predicted 6.451.
