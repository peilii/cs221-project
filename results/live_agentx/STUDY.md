# Live AgentX study

Profiling-phase requests only (cancelled excluded). Cached tokens are the server-reported `usage_prompt_cache_read_tokens`.

## 1. What drives TTFT (Spearman rank correlation with TTFT)

| run | uncached tokens | input length | cached fraction | output length | sub-agent | turn index | gap since conversation's last request | client send lag |
|---|---|---|---|---|---|---|---|---|
| balanced_c256 | +0.38 | +0.38 | +0.04 | +0.23 | -0.14 | +0.07 | +0.07 | +0.29 |
| balanced_c512 | +0.45 | +0.45 | +0.18 | +0.26 | -0.17 | +0.12 | -0.10 | +0.38 |
| default_c256 | +0.41 | +0.41 | +0.08 | +0.29 | -0.11 | +0.08 | +0.04 | +0.33 |
| default_c512 | +0.47 | +0.47 | +0.15 | +0.29 | -0.18 | +0.12 | -0.13 | +0.40 |
| learned_c256 | +0.39 | +0.39 | +0.06 | +0.28 | -0.08 | +0.05 | +0.08 | +0.30 |
| learned_c512 | +0.44 | +0.44 | +0.22 | +0.24 | -0.15 | +0.11 | -0.11 | +0.37 |

## 2. TTFT by uncached tokens (what the prefill worker actually had to compute)

| uncached tokens | balanced_c256: n / mean / p90 TTFT ms | balanced_c512: n / mean / p90 TTFT ms | default_c256: n / mean / p90 TTFT ms | default_c512: n / mean / p90 TTFT ms | learned_c256: n / mean / p90 TTFT ms | learned_c512: n / mean / p90 TTFT ms |
|---|---|---|---|---|---|---|
| 0–1000 | 57 / 82 / 87 | 117 / 135 / 98 | 56 / 91 / 89 | 119 / 131 / 99 | 57 / 93 / 90 | 119 / 111 / 100 |
| 1000–4000 | 73 / 122 / 131 | 150 / 177 / 146 | 65 / 122 / 133 | 149 / 166 / 146 | 63 / 125 / 131 | 150 / 171 / 149 |
| 4000–16000 | 47 / 211 / 332 | 79 / 235 / 353 | 44 / 212 / 341 | 77 / 220 / 343 | 40 / 206 / 322 | 78 / 224 / 350 |
| 16000–64000 | 1174 / 261 / 646 | 2882 / 277 / 626 | 1193 / 220 / 498 | 2876 / 240 / 510 | 1179 / 246 / 600 | 2869 / 287 / 656 |
| ≥64000 | 3403 / 313 / 500 | 6110 / 419 / 680 | 3432 / 307 / 496 | 6110 / 395 / 559 | 3400 / 336 / 552 | 6096 / 423 / 678 |

## 3. TTFT by gap since the conversation's previous request (seconds)

| gap s | balanced_c256: n / mean / p90 TTFT ms | balanced_c512: n / mean / p90 TTFT ms | default_c256: n / mean / p90 TTFT ms | default_c512: n / mean / p90 TTFT ms | learned_c256: n / mean / p90 TTFT ms | learned_c512: n / mean / p90 TTFT ms |
|---|---|---|---|---|---|---|
| 0–5 | 2924 / 243 / 421 | 4627 / 287 / 536 | 2953 / 218 / 398 | 4615 / 247 / 431 | 2941 / 244 / 438 | 4599 / 291 / 541 |
| 5–30 | 473 / 297 / 504 | 728 / 326 / 597 | 484 / 299 / 522 | 737 / 330 / 550 | 474 / 328 / 536 | 727 / 323 / 606 |
| 30–120 | 215 / 335 / 703 | 343 / 404 / 845 | 206 / 323 / 708 | 336 / 381 / 819 | 203 / 396 / 845 | 339 / 413 / 929 |
| 120–300 | 129 / 425 / 833 | 216 / 405 / 856 | 132 / 398 / 882 | 218 / 422 / 824 | 138 / 397 / 879 | 222 / 415 / 825 |
| ≥300 | 108 / 681 / 1663 | 118 / 746 / 1655 | 104 / 743 / 1739 | 121 / 768 / 1674 | 101 / 840 / 2126 | 122 / 787 / 1877 |

## 4. Main agent vs sub-agent, first turn vs later turns

| run | main: n / mean / p90 | sub-agent: n / mean / p90 | first turn: n / mean / p90 | cached fraction main / sub-agent |
|---|---|---|---|---|
| balanced_c256 | 2694 / 309 / 530 | 2060 / 273 / 486 | 281 / 424 / 934 | 0.000 / 0.000 |
| balanced_c512 | 4632 / 419 / 800 | 4706 / 314 / 551 | 569 / 416 / 948 | 0.000 / 0.000 |
| default_c256 | 2703 / 309 / 525 | 2087 / 242 / 458 | 269 / 434 / 951 | 0.000 / 0.000 |
| default_c512 | 4630 / 398 / 685 | 4701 / 280 / 481 | 569 / 389 / 908 | 0.000 / 0.000 |
| learned_c256 | 2677 / 340 / 599 | 2062 / 263 / 496 | 262 / 441 / 991 | 0.000 / 0.000 |
| learned_c512 | 4609 / 424 / 803 | 4703 / 320 / 567 | 563 / 405 / 943 | 0.000 / 0.000 |

## 5. Realized reuse and the slowest 1% of requests

| run | requests | server cached fraction (token-weighted) | uncached tokens / request | p99 TTFT ms | p99 requests: mean uncached k / mean input k / sub-agent share / mean gap s |
|---|---|---|---|---|---|
| balanced_c256 | 4754 | 0.000 | 109.7k | 2099 | 182.8 / 183 / 0.42 / 59 |
| balanced_c512 | 9338 | 0.000 | 100.0k | 3541 | 212.2 / 212 / 0.38 / 3 |
| default_c256 | 4790 | 0.000 | 109.6k | 2048 | 225.1 / 225 / 0.33 / 57 |
| default_c512 | 9331 | 0.000 | 100.2k | 3416 | 230.1 / 230 / 0.38 / 9 |
| learned_c256 | 4739 | 0.000 | 110.1k | 2167 | 228.3 / 228 / 0.35 / 75 |
| learned_c512 | 9312 | 0.000 | 100.2k | 3631 | 206.4 / 206 / 0.28 / -1 |

## 6. Server-side view (Prometheus export)

Per-worker gauges: mean over workers of the time-averaged value; max/mean and CV across workers measure imbalance.

| metric | balanced_c256 | balanced_c512 | default_c256 | default_c512 | learned_c256 | learned_c512 |
|---|---|---|---|---|---|---|
| frontend TTFT mean / p90 ms | 292 / 524 | – | 278 / 470 | 334 / 655 | 305 / 551 | 367 / 696 |
| router-observed TTFT mean / p90 ms (after tokenization) | 236 / 450 | – | 222 / 424 | 272 / 406 | 249 / 480 | 304 / 597 |
| tokenize mean / p90 / p99 ms | 100 / 240 / 1415 | – | 102 / 270 / 1502 | 148 / 285 / 2769 | 99 / 249 / 1471 | 150 / 272 / 2891 |
| stage `preprocess` mean ms | 101.1 | – | 103.4 | 149.0 | 100.7 | 151.7 |
| stage `route` mean ms | 0.0 | – | 0.0 | 0.0 | 0.0 | 0.0 |
| stage `transport_roundtrip` mean ms | 161.3 | – | 145.3 | 152.3 | 174.7 | 182.4 |
| router KV hit rate mean / p10 | 0.905 / 0.826 | – | 0.905 / 0.832 | 0.897 / 0.778 | 0.909 / 0.839 | 0.902 / 0.836 |
| overlap-lost events / blocks lost | 12 / 980 | – | 71 / 22273 | 246 / 50581 | 11 / 432 | 40 / 1176 |
| prefill worker active prefill tokens | 1750 (max/mean 12.38, CV 2.69) | – | 1920 (max/mean 7.98, CV 1.64) | 2163 (max/mean 1.66, CV 0.28) | 1771 (max/mean 9.48, CV 2.18) | 2021 (max/mean 6.68, CV 1.55) |
| prefill worker active requests | 0 (max/mean 10.69, CV 1.73) | – | 0 (max/mean 2.59, CV 0.54) | 0 (max/mean 2.02, CV 0.45) | 0 (max/mean 10.49, CV 1.80) | 0 (max/mean 9.26, CV 1.62) |
| decode worker active decode blocks | 13248 (max/mean 1.04, CV 0.02) | – | 13349 (max/mean 1.02, CV 0.01) | 33878 (max/mean 1.01, CV 0.01) | 13248 (max/mean 1.02, CV 0.02) | 33785 (max/mean 1.01, CV 0.01) |
| decode worker active requests | 3 (max/mean 2.14, CV 0.96) | – | 3 (max/mean 2.13, CV 0.96) | 8 (max/mean 2.07, CV 0.97) | 3 (max/mean 2.10, CV 0.96) | 8 (max/mean 2.22, CV 0.97) |
| frontend tokio worker busy ratio (mean of 48) | 572.22 | – | 606.01 | 497.35 | 613.05 | 500.52 |
