# kvroute evaluate: conversation_trace.jsonl, model results/throughput_synthetic_v2/cem_model.json

Each cell: value (change relative to `kv_default` in the same window). TTFT: lower is better. Throughput: higher is better.


## 24x arrival rate: mean TTFT

| window start | kv_default | two_tier | learned |
|---|---|---|---|
| 0 | 1797 ms (+0.0%) | 1727 ms (-3.9%) | 1882 ms (+4.7%) |
| 4000 | 596 ms (+0.0%) | 788 ms (+32.2%) | 600 ms (+0.5%) |
| 8031 | 1006 ms (+0.0%) | 1109 ms (+10.3%) | 891 ms (-11.4%) |
| mean change | +0.0% | +12.8% | -2.0% |

## 24x arrival rate: total tok/s

| window start | kv_default | two_tier | learned |
|---|---|---|---|
| 0 | 621065 (+0.0%) | 613085 (-1.3%) | 594904 (-4.2%) |
| 4000 | 629001 (+0.0%) | 593890 (-5.6%) | 603343 (-4.1%) |
| 8031 | 613540 (+0.0%) | 617614 (+0.7%) | 614973 (+0.2%) |
| mean change | +0.0% | -2.1% | -2.7% |

## concurrency 256 (closed loop): mean TTFT

| window start | kv_default | two_tier | learned |
|---|---|---|---|
| 0 | 353 ms (+0.0%) | 406 ms (+15.2%) | 380 ms (+7.7%) |
| 4000 | 325 ms (+0.0%) | 372 ms (+14.5%) | 343 ms (+5.6%) |
| 8031 | 302 ms (+0.0%) | 346 ms (+14.5%) | 323 ms (+6.9%) |
| mean change | +0.0% | +14.7% | +6.7% |

## concurrency 256 (closed loop): steady tok/s

| window start | kv_default | two_tier | learned |
|---|---|---|---|
| 0 | 460071 (+0.0%) | 459012 (-0.2%) | 458865 (-0.3%) |
| 4000 | 433869 (+0.0%) | 434046 (+0.0%) | 434406 (+0.1%) |
| 8031 | 453500 (+0.0%) | 453543 (+0.0%) | 453013 (-0.1%) |
| mean change | +0.0% | -0.1% | -0.1% |

## concurrency 512 (closed loop): mean TTFT

| window start | kv_default | two_tier | learned |
|---|---|---|---|
| 0 | 819 ms (+0.0%) | 864 ms (+5.5%) | 885 ms (+8.0%) |
| 4000 | 751 ms (+0.0%) | 785 ms (+4.5%) | 814 ms (+8.4%) |
| 8031 | 662 ms (+0.0%) | 700 ms (+5.7%) | 722 ms (+9.0%) |
| mean change | +0.0% | +5.2% | +8.5% |

## concurrency 512 (closed loop): steady tok/s

| window start | kv_default | two_tier | learned |
|---|---|---|---|
| 0 | 651758 (+0.0%) | 651733 (-0.0%) | 650614 (-0.2%) |
| 4000 | 596300 (+0.0%) | 593360 (-0.5%) | 596044 (-0.0%) |
| 8031 | 618811 (+0.0%) | 616437 (-0.4%) | 617638 (-0.2%) |
| mean change | +0.0% | -0.3% | -0.1% |