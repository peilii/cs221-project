# Steady-state screen `yaml_idle`: AgentX test sessions, 256 sessions, 20P/10D, seeds 0-15

TTFT and req/s: change vs the built-in KV router on the same seed, mean over seeds (min..max), and how many seeds improved. Other columns: absolute means.

kv_default: TTFT mean 157.8 / p50 61.7 / p90 310.0 / p99 1599 ms, 6.78 req/s

| policy | mean | p50 | p90 | p99 | req_s | prefill ms | decode side ms | uncached k/req | regret % | worker CV |
|---|---|---|---|---|---|---|---|---|---|---|
| plugin_default+progress_idle_first | -7.1% (-14.9..-2.1) 16/16 | -0.3% (-1.8..+0.8) 11/16 | -7.9% (-24.4..-1.7) 16/16 | -6.6% (-22.5..+0.2) 15/16 | +0.1% (-0.1..+0.4) 12/16 | 123.5 | 15.5 | 5.53 | 3.5 | 0.343 |
| progress_idle_first | -6.9% (-14.0..-1.4) 16/16 | -0.3% (-1.9..+1.0) 8/16 | -7.4% (-22.3..-0.1) 16/16 | -7.1% (-23.2..-0.8) 16/16 | +0.1% (-0.2..+0.3) 11/16 | 123.7 | 15.5 | 5.53 | 3.7 | 0.301 |
| yaml_default+progress_idle_first | -6.5% (-14.8..-0.6) 16/16 | -0.2% (-1.6..+1.1) 8/16 | -7.5% (-21.0..+1.9) 15/16 | -6.5% (-21.3..-1.5) 16/16 | +0.1% (-0.1..+0.4) 13/16 | 123.8 | 15.5 | 5.54 | 3.7 | 0.308 |
| kv_default | +0.0% (+0.0..+0.0) 0/16 | +0.0% (+0.0..+0.0) 0/16 | +0.0% (+0.0..+0.0) 0/16 | +0.0% (+0.0..+0.0) 0/16 | +0.0% (+0.0..+0.0) 0/16 | 132.6 | 15.5 | 5.96 | 10.4 | 0.332 |
