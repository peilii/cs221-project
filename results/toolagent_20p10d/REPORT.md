# kvroute run: toolagent_20p10d

Topology 20P/10D mocker; trace `toolagent_trace.jsonl`; train requests 0-8000, test requests 12000-20000; collection speed 16x; 4 collection rounds.

## Held-out comparison

| speed | policy | mean TTFT ms | p50 | p90 | p99 | total tok/s | prefix reuse | max worker share | share CV | mean TTFT vs kv_default |
|---|---|---|---|---|---|---|---|---|---|---|
| 8x | kv_default | 123 | 63 | 262 | 980 | 424268 | 0.523 | 0.104 | 0.56 | +0.0% |
| 8x | heuristic | 123 | 59 | 269 | 972 | 421664 | 0.516 | 0.095 | 0.43 | +0.3% |
| 8x | learned_r4 | 128 | 64 | 266 | 970 | 418087 | 0.527 | 0.117 | 0.52 | +4.0% |
| 8x | learned_r3 | 130 | 60 | 261 | 978 | 425610 | 0.529 | 0.081 | 0.30 | +5.8% |
| 8x | learned_r2 | 132 | 64 | 264 | 988 | 425348 | 0.526 | 0.092 | 0.37 | +7.3% |
| 8x | learned_r1 | 147 | 80 | 279 | 990 | 425655 | 0.524 | 0.109 | 0.67 | +19.3% |
| 8x | least_loaded | 174 | 65 | 413 | 1408 | 421017 | 0.373 | 0.053 | 0.03 | +41.6% |
| 8x | two_tier | 176 | 85 | 399 | 1358 | 424866 | 0.532 | 0.174 | 1.00 | +43.1% |
| 8x | round_robin | 230 | 73 | 558 | 1960 | 419048 | 0.373 | 0.050 | 0.00 | +86.7% |
| 16x | learned_r4 | 158 | 93 | 296 | 1000 | 699662 | 0.522 | 0.072 | 0.30 | -0.5% |
| 16x | kv_default | 159 | 95 | 300 | 993 | 717273 | 0.510 | 0.074 | 0.27 | +0.0% |
| 16x | heuristic | 161 | 95 | 301 | 976 | 688689 | 0.508 | 0.070 | 0.26 | +1.0% |
| 16x | learned_r2 | 165 | 99 | 296 | 1013 | 681048 | 0.523 | 0.072 | 0.20 | +3.4% |
| 16x | learned_r3 | 167 | 102 | 301 | 1013 | 691770 | 0.524 | 0.086 | 0.38 | +4.8% |
| 16x | learned_r1 | 169 | 100 | 305 | 1010 | 657072 | 0.525 | 0.070 | 0.30 | +6.2% |
| 16x | two_tier | 202 | 107 | 428 | 1519 | 701712 | 0.535 | 0.155 | 0.82 | +26.7% |
| 16x | least_loaded | 252 | 141 | 549 | 1737 | 699764 | 0.373 | 0.057 | 0.07 | +58.7% |
| 16x | round_robin | 515 | 221 | 1456 | 2977 | 678025 | 0.373 | 0.050 | 0.00 | +223.7% |
| 24x | learned_r3 | 609 | 257 | 1608 | 3324 | 839102 | 0.498 | 0.066 | 0.21 | -8.2% |
| 24x | learned_r4 | 646 | 246 | 1810 | 3305 | 869179 | 0.503 | 0.081 | 0.29 | -2.7% |
| 24x | kv_default | 663 | 300 | 1766 | 3117 | 809792 | 0.496 | 0.064 | 0.19 | +0.0% |
| 24x | two_tier | 672 | 357 | 1773 | 3606 | 874357 | 0.534 | 0.092 | 0.33 | +1.3% |
| 24x | heuristic | 673 | 294 | 1804 | 3226 | 866686 | 0.495 | 0.065 | 0.24 | +1.5% |
| 24x | learned_r1 | 702 | 301 | 1826 | 3306 | 876714 | 0.512 | 0.080 | 0.40 | +5.8% |
| 24x | learned_r2 | 706 | 292 | 1831 | 3457 | 870147 | 0.517 | 0.101 | 0.49 | +6.4% |
| 24x | least_loaded | 918 | 535 | 2311 | 4192 | 853871 | 0.381 | 0.058 | 0.08 | +38.4% |
| 24x | round_robin | 2355 | 1640 | 5746 | 10009 | 841392 | 0.374 | 0.050 | 0.00 | +255.1% |

![compare_8x](compare_8x.png)
![compare_16x](compare_16x.png)
![compare_24x](compare_24x.png)

## Training

| round | epsilon | samples | val R² | behavior mean TTFT ms |
|---|---|---|---|---|
| 0 | 0.3 | 8000 | 0.829 | 243 |
| 1 | 0.1 | 16000 | 0.802 | 202 |
| 2 | 0.1 | 24000 | 0.794 | 201 |
| 3 | 0.1 | 32000 | 0.799 | 194 |

![training](training_curve.png)

## What the model relies on (permutation importance, MSE increase)

| feature | importance |
|---|---|
| prefill_load_k | 0.2165 |
| isl_k | 0.1909 |
| hit_ratio | 0.0948 |
| rel_prefill_load_k | 0.0692 |
| uncached_k | 0.0689 |
| cached_k | 0.0315 |
| active_requests | 0.0058 |
| cache_gap_k | 0.0011 |

## Sample decisions of the final policy (test trace)

request `993ef28c-f824-4730-afeb-7dc3e1a0fd86` (ISL 7.6k tokens)

| rank | worker | predicted log TTFT | cached_k | uncached_k | prefill_load_k | active_requests |
|---|---|---|---|---|---|---|
| 1 | 12 (chosen) | 5.295 | 0.00 | 7.56 | 0.00 | 0.00 |
| 2 | 6 | 5.295 | 0.00 | 7.56 | 0.00 | 0.00 |
| 3 | 7 | 5.295 | 0.00 | 7.56 | 0.00 | 0.00 |

Best-cached worker 4: cached 0.51k, queued prefill 2.84k, predicted 5.425.

request `1790729a-041b-43b4-8f85-00abf98ace03` (ISL 6.2k tokens)

| rank | worker | predicted log TTFT | cached_k | uncached_k | prefill_load_k | active_requests |
|---|---|---|---|---|---|---|
| 1 | 0 (chosen) | 4.543 | 6.14 | 0.07 | 0.00 | 0.00 |
| 2 | 18 | 4.543 | 6.14 | 0.07 | 0.00 | 0.00 |
| 3 | 13 | 4.543 | 6.14 | 0.07 | 0.00 | 0.00 |

Best-cached worker 8: cached 6.21k, queued prefill 0.00k, predicted 4.556.

request `b4ab0955-50ba-49d2-b8df-222fe30a61c3` (ISL 11.0k tokens)

| rank | worker | predicted log TTFT | cached_k | uncached_k | prefill_load_k | active_requests |
|---|---|---|---|---|---|---|
| 1 | 14 (chosen) | 5.551 | 2.56 | 8.43 | 1.22 | 1.00 |
| 2 | 15 | 5.618 | 0.51 | 10.48 | 0.46 | 1.00 |
| 3 | 18 | 5.653 | 0.51 | 10.48 | 1.19 | 1.00 |

Best-cached worker 10: cached 3.07k, queued prefill 4.71k, predicted 5.662.
