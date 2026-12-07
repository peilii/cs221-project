# Balanced prefill/decode split: Mooncake toolagent, 30 workers, Dynamo default router

Training windows [0, 4000] x 4000 requests. Stable: in every window, TTFT of the last fifth of arrivals is below 1.5x that of the first fifth. Mean TTFT splits into a prefill side (arrival to KV ready on the prefill worker) and a decode side (KV ready to first token, including the wait for a decode slot); the growth columns show how much each side grows from the highest stable rate to the first unstable one. Bottleneck: the side that grows more, or both when the smaller growth is at least half the larger.

| split | highest stable rate | mean TTFT there (ms) | prefill / decode side there (ms) | ITL there (ms) | first unstable rate | prefill side growth (ms) | decode side growth (ms) | bottleneck |
|---|---|---|---|---|---|---|---|---|
| 8P/22D | 12x | 1041 | 1027 / 13 | 9.4 | 13x | +2022 | +0 | prefill |
| 10P/20D | 15x | 951 | 934 / 17 | 12.0 | 16x | +1093 | +0 | prefill |
| 12P/18D | 18x | 859 | 836 / 23 | 15.8 | 19x | +858 | +0 | prefill |
| 14P/16D | 21x | 790 | 760 / 30 | 20.2 | 22x | +702 | -0 | prefill |
| 16P/14D | 24x | 729 | 692 / 37 | 24.6 | 25x | +410 | +0 | prefill |
| 17P/13D | 25x | 669 | 630 / 39 | 26.3 | 26x | +262 | -0 | prefill |
| 18P/12D | 27x | 763 | 721 / 42 | 27.9 | 28x | +344 | +1 | prefill |
| 19P/11D | 26x | 392 | 331 / 61 | 28.8 | 27x | +88 | +69 | both |
| 20P/10D | 22x | 228 | 180 / 48 | 29.1 | 23x | +6 | +22 | decode |
| 22P/8D | 16x | 171 | 126 / 45 | 29.6 | 17x | +2 | +23 | decode |
| 24P/6D | 12x | 178 | 120 / 58 | 30.7 | 13x | +0 | +155 | decode |
