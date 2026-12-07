# kvroute run: train_in_system

Topology 18P/12D mocker; trace `toolagent_trace.jsonl`; train requests 0-8000, test requests 12000-20000; collection speed 20x; 4 collection rounds; router settings for collection and the learned policies: `{"router_prefill_load_model": "ais", "router_queue_threshold": 0.25, "router_queue_policy": "wspt"}`.

## Held-out comparison

| speed | policy | mean TTFT ms | p50 | p90 | p99 | total tok/s | prefix reuse | max worker share | share CV | mean TTFT vs kv_default |
|---|---|---|---|---|---|---|---|---|---|---|
| 16x | kv_default_same_settings | 155 | 91 | 294 | 1003 | 695962 | 0.516 | 0.086 | 0.39 | -6.5% |
| 16x | learned_r2 | 156 | 93 | 293 | 994 | 701881 | 0.519 | 0.088 | 0.30 | -5.9% |
| 16x | learned_r1 | 157 | 94 | 294 | 998 | 714920 | 0.522 | 0.071 | 0.24 | -5.4% |
| 16x | learned_r4 | 159 | 96 | 286 | 1008 | 684328 | 0.523 | 0.089 | 0.41 | -4.4% |
| 16x | learned_r3 | 160 | 96 | 288 | 973 | 723407 | 0.524 | 0.077 | 0.22 | -3.5% |
| 16x | heuristic | 166 | 101 | 312 | 1003 | 706159 | 0.502 | 0.092 | 0.44 | -0.3% |
| 16x | kv_default | 166 | 100 | 309 | 996 | 727542 | 0.503 | 0.085 | 0.32 | +0.0% |
| 16x | two_tier | 202 | 104 | 439 | 1491 | 717466 | 0.532 | 0.151 | 0.73 | +21.9% |
| 16x | least_loaded | 284 | 175 | 631 | 1850 | 728435 | 0.374 | 0.063 | 0.06 | +70.7% |
| 16x | round_robin | 584 | 282 | 1537 | 3399 | 676192 | 0.378 | 0.056 | 0.00 | +251.9% |
| 20x | kv_default_same_settings | 176 | 113 | 318 | 1024 | 818908 | 0.510 | 0.090 | 0.35 | -13.8% |
| 20x | learned_r4 | 177 | 115 | 311 | 1006 | 794467 | 0.517 | 0.087 | 0.39 | -13.0% |
| 20x | learned_r1 | 178 | 117 | 309 | 1045 | 810922 | 0.516 | 0.081 | 0.25 | -12.6% |
| 20x | learned_r2 | 178 | 117 | 316 | 1015 | 782152 | 0.510 | 0.084 | 0.26 | -12.5% |
| 20x | learned_r3 | 179 | 119 | 316 | 1014 | 847927 | 0.515 | 0.070 | 0.21 | -12.0% |
| 20x | heuristic | 202 | 154 | 367 | 1012 | 780747 | 0.497 | 0.071 | 0.20 | -0.7% |
| 20x | kv_default | 204 | 158 | 375 | 1016 | 802608 | 0.497 | 0.068 | 0.19 | +0.0% |
| 20x | two_tier | 247 | 121 | 549 | 1735 | 804920 | 0.536 | 0.085 | 0.34 | +21.3% |
| 20x | least_loaded | 405 | 227 | 901 | 2229 | 788508 | 0.375 | 0.064 | 0.11 | +98.7% |
| 20x | round_robin | 1101 | 637 | 2845 | 5497 | 745537 | 0.378 | 0.056 | 0.00 | +440.2% |
| 24x | kv_default_same_settings | 199 | 141 | 348 | 1130 | 901693 | 0.511 | 0.090 | 0.32 | -27.4% |
| 24x | learned_r4 | 202 | 145 | 352 | 1093 | 920533 | 0.512 | 0.076 | 0.23 | -26.4% |
| 24x | learned_r1 | 204 | 150 | 346 | 1091 | 918045 | 0.516 | 0.076 | 0.24 | -25.7% |
| 24x | learned_r3 | 206 | 151 | 356 | 1133 | 845245 | 0.508 | 0.070 | 0.20 | -25.0% |
| 24x | learned_r2 | 206 | 155 | 351 | 1075 | 850679 | 0.506 | 0.078 | 0.23 | -24.8% |
| 24x | kv_default | 274 | 216 | 506 | 1126 | 880590 | 0.488 | 0.072 | 0.16 | +0.0% |
| 24x | heuristic | 277 | 220 | 493 | 1087 | 863885 | 0.481 | 0.068 | 0.12 | +0.8% |
| 24x | two_tier | 321 | 185 | 716 | 2242 | 904943 | 0.534 | 0.071 | 0.15 | +17.2% |
| 24x | least_loaded | 854 | 665 | 1811 | 3105 | 903768 | 0.378 | 0.068 | 0.09 | +211.2% |
| 24x | round_robin | 2383 | 1665 | 5220 | 11443 | 839393 | 0.378 | 0.056 | 0.00 | +768.8% |
| 27x | kv_default_same_settings | 258 | 184 | 459 | 1492 | 949624 | 0.498 | 0.077 | 0.23 | -54.1% |
| 27x | learned_r4 | 269 | 184 | 489 | 1715 | 935715 | 0.506 | 0.074 | 0.20 | -52.2% |
| 27x | learned_r3 | 270 | 184 | 490 | 1686 | 929929 | 0.508 | 0.081 | 0.24 | -52.1% |
| 27x | learned_r1 | 289 | 204 | 557 | 1614 | 936092 | 0.514 | 0.078 | 0.31 | -48.6% |
| 27x | learned_r2 | 296 | 214 | 534 | 1732 | 944304 | 0.506 | 0.077 | 0.24 | -47.6% |
| 27x | two_tier | 492 | 275 | 1139 | 2846 | 938468 | 0.535 | 0.079 | 0.22 | -12.7% |
| 27x | kv_default | 563 | 490 | 1027 | 1743 | 940072 | 0.477 | 0.066 | 0.08 | +0.0% |
| 27x | heuristic | 572 | 506 | 1023 | 1874 | 898716 | 0.478 | 0.066 | 0.11 | +1.5% |
| 27x | least_loaded | 2794 | 2645 | 5078 | 8069 | 865579 | 0.375 | 0.061 | 0.08 | +395.9% |
| 27x | round_robin | 3734 | 3103 | 7085 | 15097 | 884519 | 0.378 | 0.056 | 0.00 | +562.7% |

![compare_16x](compare_16x.png)
![compare_20x](compare_20x.png)
![compare_24x](compare_24x.png)
![compare_27x](compare_27x.png)

## Training

| round | epsilon | samples | val R² | behavior mean TTFT ms |
|---|---|---|---|---|
| 0 | 0.3 | 8000 | 0.866 | 287 |
| 1 | 0.1 | 16000 | 0.826 | 219 |
| 2 | 0.1 | 24000 | 0.832 | 218 |
| 3 | 0.1 | 32000 | 0.828 | 222 |

![training](training_curve.png)

## What the model relies on (permutation importance, MSE increase)

| feature | importance |
|---|---|
| prefill_load_k | 0.1956 |
| hit_ratio | 0.0968 |
| uncached_k | 0.0853 |
| isl_k | 0.0688 |
| cached_k | 0.0592 |
| active_requests | 0.0307 |
| isl_over_capacity | 0.0288 |
| rel_prefill_load_k | 0.0237 |
| busy | 0.0228 |
| rel_active_requests | 0.0194 |
| idle_frac | 0.0051 |
| mean_prefill_load_k | 0.0035 |
| cache_gap_k | 0.0020 |
| num_workers_div20 | 0.0000 |
| decode_cost_k | 0.0000 |

## Sample decisions of the final policy (test trace)

request `00000000-0000-0000-0000-000000000007` (ISL 7.6k tokens)

| rank | worker | predicted log TTFT | cached_k | uncached_k | prefill_load_k | active_requests |
|---|---|---|---|---|---|---|
| 1 | 7 (chosen) | 5.199 | 0.00 | 7.56 | 0.00 | 0.00 |
| 2 | 5 | 5.199 | 0.00 | 7.56 | 0.00 | 0.00 |
| 3 | 14 | 5.199 | 0.00 | 7.56 | 0.00 | 0.00 |

Best-cached worker 17: cached 0.51k, queued prefill 2.84k, predicted 5.285.

request `00000000-0000-0000-0000-000000000bf0` (ISL 15.6k tokens)

| rank | worker | predicted log TTFT | cached_k | uncached_k | prefill_load_k | active_requests |
|---|---|---|---|---|---|---|
| 1 | 12 | 5.910 | 0.51 | 15.12 | 0.00 | 0.00 |
| 2 | 9 | 5.910 | 0.51 | 15.12 | 0.00 | 0.00 |
| 3 | 11 (chosen) | 5.910 | 0.51 | 15.12 | 0.00 | 0.00 |

Best-cached worker 14: cached 14.34k, queued prefill 24.64k, predicted 6.238.

request `00000000-0000-0000-0000-0000000016f8` (ISL 12.0k tokens)

| rank | worker | predicted log TTFT | cached_k | uncached_k | prefill_load_k | active_requests |
|---|---|---|---|---|---|---|
| 1 | 7 | 5.705 | 0.51 | 11.50 | 0.00 | 0.00 |
| 2 | 14 | 5.705 | 0.51 | 11.50 | 0.00 | 0.00 |
| 3 | 17 | 5.705 | 0.51 | 11.50 | 0.00 | 0.00 |

Best-cached worker 16: cached 3.07k, queued prefill 7.18k, predicted 5.899.
