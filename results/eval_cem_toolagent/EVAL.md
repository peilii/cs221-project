# kvroute evaluate: toolagent_trace.jsonl, model results/throughput_synthetic_v2/cem_model.json

Each cell: value (change relative to `kv_default` in the same window). TTFT: lower is better. Throughput: higher is better.


## 24x arrival rate: mean TTFT

| window start | kv_default | two_tier | learned |
|---|---|---|---|
| 12000 | 225 ms (+0.0%) | 288 ms (+27.7%) | 203 ms (-9.7%) |
| 16000 | 267 ms (+0.0%) | 310 ms (+15.8%) | 226 ms (-15.6%) |
| 19608 | 286 ms (+0.0%) | 363 ms (+27.0%) | 267 ms (-6.7%) |
| mean change | +0.0% | +23.5% | -10.7% |

## 24x arrival rate: total tok/s

| window start | kv_default | two_tier | learned |
|---|---|---|---|
| 12000 | 635885 (+0.0%) | 673573 (+5.9%) | 665370 (+4.6%) |
| 16000 | 627926 (+0.0%) | 669256 (+6.6%) | 644268 (+2.6%) |
| 19608 | 710347 (+0.0%) | 677511 (-4.6%) | 693529 (-2.4%) |
| mean change | +0.0% | +2.6% | +1.6% |

## concurrency 256 (closed loop): mean TTFT

| window start | kv_default | two_tier | learned |
|---|---|---|---|
| 12000 | 217 ms (+0.0%) | 236 ms (+8.8%) | 224 ms (+2.9%) |
| 16000 | 208 ms (+0.0%) | 225 ms (+8.3%) | 213 ms (+2.7%) |
| 19608 | 216 ms (+0.0%) | 236 ms (+8.8%) | 224 ms (+3.3%) |
| mean change | +0.0% | +8.6% | +3.0% |

## concurrency 256 (closed loop): steady tok/s

| window start | kv_default | two_tier | learned |
|---|---|---|---|
| 12000 | 600918 (+0.0%) | 601750 (+0.1%) | 598911 (-0.3%) |
| 16000 | 601790 (+0.0%) | 599972 (-0.3%) | 601880 (+0.0%) |
| 19608 | 623650 (+0.0%) | 621570 (-0.3%) | 623666 (+0.0%) |
| mean change | +0.0% | -0.2% | -0.1% |

## concurrency 512 (closed loop): mean TTFT

| window start | kv_default | two_tier | learned |
|---|---|---|---|
| 12000 | 543 ms (+0.0%) | 550 ms (+1.2%) | 542 ms (-0.3%) |
| 16000 | 503 ms (+0.0%) | 517 ms (+2.9%) | 497 ms (-1.2%) |
| 19608 | 565 ms (+0.0%) | 560 ms (-0.8%) | 547 ms (-3.2%) |
| mean change | +0.0% | +1.1% | -1.6% |

## concurrency 512 (closed loop): steady tok/s

| window start | kv_default | two_tier | learned |
|---|---|---|---|
| 12000 | 784815 (+0.0%) | 788996 (+0.5%) | 779434 (-0.7%) |
| 16000 | 800777 (+0.0%) | 804179 (+0.4%) | 803350 (+0.3%) |
| 19608 | 806855 (+0.0%) | 796675 (-1.3%) | 798458 (-1.0%) |
| mean change | +0.0% | -0.1% | -0.5% |