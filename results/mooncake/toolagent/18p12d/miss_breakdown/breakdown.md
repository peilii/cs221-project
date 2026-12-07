# Prompt tokens per request by source, Mooncake tool-agent trace, 18P/12D (thousands)

Mean over the five held-out 4,000-request windows; mean TTFT is over all requests of the window.

## All requests

| load | router | local hit | conflict | capacity | compulsory | recomputed | conflict share of recomputed | mean TTFT ms |
|---|---|---|---|---|---|---|---|---|
| 16x | Default router | 3.92 | 0.33 | 0.01 | 4.03 | 4.37 | 8% | 175 |
| 16x | Progress-aware load | 4.02 | 0.23 | 0.01 | 4.03 | 4.27 | 5% | 163 |
| 16x | Progress-aware load + queue, WSPT | 4.02 | 0.23 | 0.01 | 4.03 | 4.27 | 5% | 160 |
| 20x | Default router | 3.81 | 0.43 | 0.01 | 4.03 | 4.47 | 10% | 223 |
| 20x | Progress-aware load | 3.99 | 0.26 | 0.01 | 4.03 | 4.30 | 6% | 192 |
| 20x | Progress-aware load + queue, WSPT | 3.97 | 0.28 | 0.01 | 4.03 | 4.32 | 6% | 181 |
| 27x | Default router | 3.71 | 0.51 | 0.04 | 4.03 | 4.58 | 11% | 735 |
| 27x | Progress-aware load | 3.90 | 0.33 | 0.02 | 4.03 | 4.38 | 7% | 450 |
| 27x | Progress-aware load + queue, WSPT | 3.85 | 0.36 | 0.05 | 4.03 | 4.43 | 8% | 270 |
| 30x | Default router | 3.66 | 0.46 | 0.13 | 4.03 | 4.62 | 10% | 1683 |
| 30x | Progress-aware load | 3.87 | 0.30 | 0.08 | 4.03 | 4.41 | 7% | 1284 |
| 30x | Progress-aware load + queue, WSPT | 3.80 | 0.32 | 0.13 | 4.03 | 4.48 | 7% | 343 |

## Without the first 1000 requests of each window (caches start empty)

| load | router | local hit | conflict | capacity | compulsory | recomputed | conflict share of recomputed | mean TTFT ms |
|---|---|---|---|---|---|---|---|---|
| 16x | Default router | 4.15 | 0.37 | 0.00 | 3.77 | 4.15 | 9% | 175 |
| 16x | Progress-aware load | 4.27 | 0.25 | 0.00 | 3.77 | 4.02 | 6% | 163 |
| 16x | Progress-aware load + queue, WSPT | 4.27 | 0.25 | 0.00 | 3.77 | 4.02 | 6% | 160 |
| 20x | Default router | 4.03 | 0.48 | 0.00 | 3.77 | 4.26 | 11% | 223 |
| 20x | Progress-aware load | 4.23 | 0.29 | 0.00 | 3.77 | 4.06 | 7% | 192 |
| 20x | Progress-aware load + queue, WSPT | 4.21 | 0.31 | 0.00 | 3.77 | 4.08 | 8% | 181 |
| 27x | Default router | 3.91 | 0.58 | 0.03 | 3.77 | 4.38 | 13% | 735 |
| 27x | Progress-aware load | 4.12 | 0.39 | 0.01 | 3.77 | 4.17 | 9% | 450 |
| 27x | Progress-aware load + queue, WSPT | 4.08 | 0.41 | 0.03 | 3.77 | 4.22 | 10% | 270 |
| 30x | Default router | 3.85 | 0.53 | 0.14 | 3.77 | 4.45 | 12% | 1683 |
| 30x | Progress-aware load | 4.10 | 0.34 | 0.08 | 3.77 | 4.20 | 8% | 1284 |
| 30x | Progress-aware load + queue, WSPT | 4.02 | 0.38 | 0.12 | 3.78 | 4.28 | 9% | 343 |

Checks: mean TTFT equals the screen's in 60 of 60 runs; requests reusing more than a block beyond what the window had computed: 0.
