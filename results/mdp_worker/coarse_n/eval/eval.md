# Per-worker MDP policies: AgentX test sessions, 512 sessions, 8P/6D, seeds 0-15

TTFT and req/s: change vs the built-in KV router on the same seed, mean over seeds (min..max), and how many seeds improved. mean_lb counts steady-state requests that never got a first token as waiting until the run ended; the other TTFT columns cover finished requests only. done % = steady-state arrivals that finished. Other columns: absolute means. All learned policies use progress-aware load.

kv_default: TTFT mean 508.9 (with unfinished 670.4) / p50 95.7 / p90 1335.1 / p99 6128 ms, 10.10 req/s, 99.92% finished. Same per-seed means as the stored hiconc_l512_8p6d screen: True.

| policy | mean_lb | mean | p50 | p90 | p99 | req_s | done % | uncached k/req | regret % | worker CV |
|---|---|---|---|---|---|---|---|---|---|---|
| kv_default | +0.0% (+0.0..+0.0) 0/16 | +0.0% (+0.0..+0.0) 0/16 | +0.0% (+0.0..+0.0) 0/16 | +0.0% (+0.0..+0.0) 0/16 | +0.0% (+0.0..+0.0) 0/16 | +0.0% (+0.0..+0.0) 0/16 | 99.92 | 8.80 | 37.04 | 0.07 |
| progress | -21.8% (-29.4..-10.2) 16/16 | -28.1% (-39.5..-17.4) 16/16 | -4.6% (-8.8..-1.1) 16/16 | -36.1% (-53.1..-22.7) 16/16 | -19.1% (-37.7..+3.3) 15/16 | +0.2% (+0.0..+0.5) 16/16 | 99.92 | 6.54 | 15.98 | 0.10 |
| baseline | -21.9% (-31.6..-8.5) 16/16 | -28.4% (-40.0..-12.0) 16/16 | -4.5% (-8.2..-0.7) 16/16 | -37.6% (-51.9..-15.6) 16/16 | -21.3% (-36.2..+17.2) 15/16 | +0.3% (+0.0..+0.5) 16/16 | 99.92 | 6.56 | 16.13 | 0.11 |
| model_based_vi | +1734.8% (+1054.6..+2480.9) 0/16 | -66.7% (-75.4..-53.8) 16/16 | -40.9% (-47.2..-37.5) 16/16 | -74.4% (-84.9..-60.7) 16/16 | -67.7% (-75.4..-58.0) 16/16 | -48.4% (-54.1..-42.5) 0/16 | 93.73 | 5.17 | 5.94 | 0.46 |
| monte_carlo | +131.9% (-12.0..+373.8) 1/16 | +171.9% (-14.1..+511.4) 1/16 | +400.5% (-1.9..+2589.2) 2/16 | +194.3% (-15.9..+398.6) 1/16 | +90.1% (-18.0..+900.5) 2/16 | -0.9% (-2.3..-0.1) 0/16 | 99.92 | 14.85 | 51.76 | 0.07 |
| sarsa | +29355.2% (+20461.8..+39863.2) 0/16 | no request finished | no request finished | no request finished | no request finished | -95.3% (-95.8..-94.8) 0/16 | 0.00 | nan | 0.00 | nan |
| q_learning | +26035.9% (+17747.5..+36988.9) 0/16 | -83.9% (-89.6..-74.6) 16/16 | -28.6% (-53.1..+4.6) 15/16 | -89.8% (-93.7..-84.5) 16/16 | -96.9% (-98.3..-94.6) 16/16 | -94.6% (-95.2..-94.0) 0/16 | 10.11 | 2.73 | 29.57 | 1.04 |
