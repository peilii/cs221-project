# kvroute evaluate: conversation_trace.jsonl, model results/toolagent_20p10d/model.json

Mean TTFT relative to `kv_default` per trace window (negative is better).


## 24x arrival rate

| window start | kv_default | two_tier | least_loaded | learned |
|---|---|---|---|---|
| 0 | 1815 ms (+0.0%) | 1892 ms (+4.2%) | 2231 ms (+22.9%) | 1741 ms (-4.1%) |
| 3000 | 968 ms (+0.0%) | 1003 ms (+3.6%) | 1251 ms (+29.2%) | 851 ms (-12.0%) |
| 6000 | 845 ms (+0.0%) | 751 ms (-11.1%) | 1025 ms (+21.3%) | 647 ms (-23.4%) |
| 8031 | 1014 ms (+0.0%) | 958 ms (-5.5%) | 1336 ms (+31.7%) | 1014 ms (-0.1%) |
| mean delta | +0.0% | -2.2% | +26.3% | -9.9% |

## 32x arrival rate

| window start | kv_default | two_tier | least_loaded | learned |
|---|---|---|---|---|
| 0 | 7627 ms (+0.0%) | 6801 ms (-10.8%) | 8257 ms (+8.3%) | 6954 ms (-8.8%) |
| 3000 | 6018 ms (+0.0%) | 5557 ms (-7.7%) | 6668 ms (+10.8%) | 5539 ms (-8.0%) |
| 6000 | 4519 ms (+0.0%) | 4328 ms (-4.2%) | 5349 ms (+18.4%) | 4081 ms (-9.7%) |
| 8031 | 4849 ms (+0.0%) | 4426 ms (-8.7%) | 5598 ms (+15.5%) | 4167 ms (-14.1%) |
| mean delta | +0.0% | -7.9% | +13.2% | -10.1% |

## 44x arrival rate

| window start | kv_default | two_tier | least_loaded | learned |
|---|---|---|---|---|
| 0 | 12857 ms (+0.0%) | 12699 ms (-1.2%) | 13650 ms (+6.2%) | 10700 ms (-16.8%) |
| 3000 | 11027 ms (+0.0%) | 10563 ms (-4.2%) | 11761 ms (+6.7%) | 8865 ms (-19.6%) |
| 6000 | 9366 ms (+0.0%) | 9171 ms (-2.1%) | 9945 ms (+6.2%) | 7695 ms (-17.8%) |
| 8031 | 9502 ms (+0.0%) | 9010 ms (-5.2%) | 10153 ms (+6.8%) | 7403 ms (-22.1%) |
| mean delta | +0.0% | -3.2% | +6.5% | -19.1% |