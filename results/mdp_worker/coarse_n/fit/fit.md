# Routing as a per-worker MDP: four RL algorithms on the same logged experience

Data: 96 replays of the training sessions at 8P/6D, 512 sessions, behavior = Dynamo default cost + progress-aware load with epsilon 0.01; steady state only: 365001 decisions x 8 workers (1.0% exploratory). Local states 30 (queued prefill x requests in prefill), actions 7 (uncached bucket of an accepted request, or NONE), gamma 0.98 per decision. Routing only uses (state, uncached) cells with >= 20 visits. Bucket edges: uncached [1.0, 4.0, 16.0, 64.0, 128.0]k, queued prefill [0.001, 8.0, 32.0, 128.0, 512.0]k, requests [1.0, 2.0, 3.0, 5.0].

Compiled plugin network vs table on 34672 logged candidates: max |cost difference| 0.00e+00.
Model-based value iteration: 950 sweeps, last change 9.3e-11, greedy routing stable.

## Visits per local state

| state | worker-decisions | accepted | accepted by uncached bucket (<1k, 1-4k, 4-16k, 16-64k, 64-128k, >=128k) |
|---|---|---|---|
| L idle, n 0 | 2055726 | 282850 | 79001 / 122664 / 51232 / 23920 / 4754 / 1279 |
| L <8k, n 1 | 224783 | 24711 | 6836 / 11559 / 4793 / 1264 / 181 / 78 |
| L 8-32k, n 1 | 125229 | 10821 | 2729 / 5174 / 2162 / 616 / 96 / 44 |
| L 32-128k, n 1 | 107224 | 5921 | 1584 / 2943 / 1068 / 239 / 52 / 35 |
| L 128-512k, n >=5 | 62113 | 7714 | 1171 / 3636 / 1631 / 755 / 253 / 268 |
| L 8-32k, n 2 | 60146 | 5505 | 1421 / 2510 / 1101 / 379 / 69 / 25 |
| L <8k, n 2 | 53684 | 5999 | 1661 / 2713 / 1194 / 339 / 72 / 20 |
| L 32-128k, n 2 | 44691 | 2746 | 723 / 1340 / 512 / 129 / 28 / 14 |
| L idle, n 1 | 44110 | 6174 | 1715 / 2704 / 1120 / 527 / 83 / 25 |
| L 8-32k, n 3-4 | 33509 | 3332 | 790 / 1543 / 686 / 243 / 53 / 17 |
| L 32-128k, n 3-4 | 25108 | 1859 | 441 / 880 / 361 / 135 / 31 / 11 |
| L 32-128k, n >=5 | 19029 | 2556 | 484 / 1233 / 481 / 276 / 62 / 20 |
| L 128-512k, n 1 | 19012 | 317 | 75 / 171 / 49 / 9 / 7 / 6 |
| L <8k, n 3-4 | 16620 | 1905 | 506 / 857 / 394 / 119 / 20 / 9 |
| L >=512k, n >=5 | 9447 | 908 | 150 / 352 / 233 / 86 / 30 / 57 |
| L 8-32k, n >=5 | 7341 | 957 | 210 / 433 / 169 / 114 / 24 / 7 |
| L 128-512k, n 2 | 5774 | 122 | 28 / 55 / 26 / 8 / 4 / 1 |
| L 128-512k, n 3-4 | 3457 | 171 | 29 / 85 / 32 / 14 / 6 / 5 |
| L <8k, n >=5 | 1574 | 208 | 52 / 82 / 47 / 23 / 4 / 0 |
| L idle, n 2 | 1061 | 177 | 43 / 74 / 29 / 28 / 2 / 1 |
| L idle, n 3-4 | 207 | 33 | 11 / 11 / 9 / 1 / 1 / 0 |
| L idle, n >=5 | 93 | 14 | 1 / 8 / 4 / 1 / 0 / 0 |
| L >=512k, n 3-4 | 61 | 1 | 0 / 0 / 1 / 0 / 0 / 0 |
| L >=512k, n 2 | 9 | 0 | 0 / 0 / 0 / 0 / 0 / 0 |

## Decisions on logged steps (non-exploratory)

Share of logged decisions where the policy sends the request to a worker in a different (state, uncached) cell than the behavior did.

| algorithm | differs from behavior |
|---|---|
| model_based_vi | 6.1% |
| monte_carlo | 5.3% |
| sarsa | 11.7% |
| q_learning | 12.3% |

Pairwise: share of decisions in a different cell.

| | model_based_vi | monte_carlo | sarsa | q_learning |
|---|---|---|---|---|
| model_based_vi | 0.0% | 6.1% | 8.8% | 8.3% |
| monte_carlo | 6.1% | 0.0% | 12.6% | 13.1% |
| sarsa | 8.8% | 12.6% | 0.0% | 3.7% |
| q_learning | 8.3% | 13.1% | 3.7% | 0.0% |

## Marginal cost of routing a request to a worker (discounted seconds of holding; lower is picked)

Cells with the most accepted requests.

| worker state | uncached | accepted | model_based_vi | monte_carlo | sarsa | q_learning |
|---|---|---|---|---|---|---|
| L idle, n 0 | 1-4k | 122664 | 0.061 | 0.048 | 0.156 | 0.118 |
| L idle, n 0 | <1k | 79001 | 0.033 | 0.044 | 0.104 | 0.075 |
| L idle, n 0 | 4-16k | 51232 | 0.184 | 0.178 | 0.281 | 0.233 |
| L idle, n 0 | 16-64k | 23920 | 1.002 | 0.824 | 0.938 | 0.957 |
| L <8k, n 1 | 1-4k | 11559 | 0.137 | 0.108 | 0.139 | 0.106 |
| L <8k, n 1 | <1k | 6836 | 0.090 | 0.086 | 0.086 | 0.044 |
| L 8-32k, n 1 | 1-4k | 5174 | 0.424 | 0.464 | 0.564 | 0.403 |
| L <8k, n 1 | 4-16k | 4793 | 0.408 | 0.228 | 0.468 | 0.364 |
| L idle, n 0 | 64-128k | 4754 | 1.777 | 2.055 | 1.434 | 1.703 |
| L 128-512k, n >=5 | 1-4k | 3636 | 0.506 | 7.465 | 2.855 | 1.999 |
| L 32-128k, n 1 | 1-4k | 2943 | 0.555 | 1.041 | 1.043 | 0.548 |
| L 8-32k, n 1 | <1k | 2729 | 0.358 | 0.402 | 0.504 | 0.329 |
| L <8k, n 2 | 1-4k | 2713 | 0.195 | 0.141 | 0.264 | 0.198 |
| L idle, n 1 | 1-4k | 2704 | 0.103 | 0.079 | 0.173 | 0.114 |
| L 8-32k, n 2 | 1-4k | 2510 | 0.546 | 0.476 | 0.746 | 0.568 |
| L 8-32k, n 1 | 4-16k | 2162 | 0.623 | 0.587 | 0.772 | 0.590 |
| L idle, n 1 | <1k | 1715 | 0.055 | 0.066 | 0.062 | 0.050 |
| L <8k, n 2 | <1k | 1661 | 0.131 | 0.076 | 0.139 | 0.121 |
| L 128-512k, n >=5 | 4-16k | 1631 | 1.197 | 8.315 | 2.462 | 1.802 |
| L 32-128k, n 1 | <1k | 1584 | 0.493 | 0.932 | 0.878 | 0.385 |
| L 8-32k, n 3-4 | 1-4k | 1543 | 0.476 | 0.481 | 0.778 | 0.436 |
| L 8-32k, n 2 | <1k | 1421 | 0.448 | 0.413 | 0.585 | 0.446 |
| L 32-128k, n 2 | 1-4k | 1340 | 0.900 | 1.040 | 1.741 | 0.735 |
| L idle, n 0 | >=128k | 1279 | 2.738 | 3.263 | 1.822 | 2.143 |
