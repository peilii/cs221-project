# Steady-state screen `paths`: AgentX test sessions, 256 sessions, 20P/10D, seeds 0-15

TTFT and req/s: change vs the built-in KV router on the same seed, mean over seeds (min..max), and how many seeds improved. Other columns: absolute means.

kv_default: TTFT mean 157.8 / p50 61.7 / p90 310.0 / p99 1599 ms, 6.78 req/s

| policy | mean | p50 | p90 | p99 | req_s | prefill ms | decode side ms | uncached k/req | regret % | worker CV |
|---|---|---|---|---|---|---|---|---|---|---|
| kv_default | +0.0% (+0.0..+0.0) 0/16 | +0.0% (+0.0..+0.0) 0/16 | +0.0% (+0.0..+0.0) 0/16 | +0.0% (+0.0..+0.0) 0/16 | +0.0% (+0.0..+0.0) 0/16 | 132.6 | 15.5 | 5.96 | 10.4 | 0.332 |
| yaml_default | +0.4% (-6.8..+12.4) 7/16 | -0.0% (-0.9..+1.5) 11/16 | -0.2% (-10.9..+13.1) 8/16 | +1.4% (-19.4..+31.4) 10/16 | +0.0% (-0.2..+0.2) 9/16 | 132.5 | 15.5 | 5.95 | 10.1 | 0.314 |
| plugin_default_equivalent | +1.3% (-6.1..+6.6) 6/16 | +0.3% (-1.1..+1.7) 7/16 | +0.9% (-13.3..+9.0) 6/16 | +1.7% (-10.1..+16.5) 6/16 | +0.0% (-0.2..+0.3) 8/16 | 133.2 | 15.5 | 5.98 | 10.7 | 0.303 |
