# Steady-state screen `store`: AgentX test sessions, 512 sessions, 8P/6D, host KV tier 32M tokens per prefill worker, KVCR peer pulls, seeds 0-15

TTFT and req/s: change vs the built-in KV router on the same seed, mean over seeds (min..max), and how many seeds improved. Other columns: absolute means.

kv_default: TTFT mean 278.9 / p50 90.8 / p90 669.6 / p99 2832 ms, 10.15 req/s

| policy | mean | p50 | p90 | p99 | req_s | prefill ms | decode side ms | uncached k/req | regret % | worker CV | queued % | queue wait ms | queue wait ms, >=32k uncached |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| progress | -8.2% (-18.5..-1.1) 16/16 | -1.3% (-3.8..+0.9) 14/16 | -15.3% (-29.7..-4.0) 16/16 | -7.8% (-24.0..+9.0) 12/16 | +0.1% (-0.1..+0.3) 12/16 | 129.5 | 38.5 | 5.54 | 22.9 | 0.135 | 0.00 | 0.0 | 0.0 |
| kv_default | +0.0% (+0.0..+0.0) 0/16 | +0.0% (+0.0..+0.0) 0/16 | +0.0% (+0.0..+0.0) 0/16 | +0.0% (+0.0..+0.0) 0/16 | +0.0% (+0.0..+0.0) 0/16 | 127.9 | 38.5 | 5.53 | 55.8 | 0.137 | 0.00 | 0.0 | 0.0 |
| progress_busy0.25_wspt_bypass64k | +1.7% (-12.9..+23.8) 7/16 | -0.4% (-3.5..+1.3) 9/16 | -6.9% (-20.5..+12.3) 15/16 | +25.3% (-27.6..+118.1) 4/16 | -0.1% (-0.6..+0.1) 4/16 | 129.3 | 38.5 | 5.49 | 19.1 | 0.140 | 3.55 | 50.9 | 44.5 |
| progress_busy0.25_fcfs | +13.6% (-8.2..+50.5) 3/16 | -0.6% (-3.2..+1.3) 11/16 | +1.9% (-19.7..+29.5) 8/16 | +54.4% (-9.1..+218.2) 2/16 | -0.1% (-0.5..+0.1) 6/16 | 129.3 | 38.6 | 5.51 | 19.1 | 0.112 | 3.77 | 84.2 | 48.7 |
