# Routing MDP: four RL algorithms on the same logged experience

Data: 96 replays of the training sessions at 8P/6D, 512 sessions, behavior = Dynamo default cost + progress-aware load with epsilon 0.01; steady state only: 364288 steps (1.0% exploratory). States 8, actions 30, gamma 0.9, actions need >= 20 visits in a state to be picked. Bucket edges (k tokens): uncached [1.0, 4.0, 16.0, 64.0], worker queue [0.001, 8.0, 32.0, 128.0, 512.0], mean queue (state) [0.001, 4.0, 16.0, 64.0, 128.0, 256.0, 512.0].

Compiled plugin network vs table on 52082 logged decisions: max |cost difference| 0.00e+00.

## Visits per state

| state (mean queued prefill) | steps | actions with >= N_MIN visits |
|---|---|---|
| 0-0.001k | 58818 | 5 |
| 0.001-4k | 145436 | 15 |
| 4-16k | 101723 | 20 |
| 16-64k | 44654 | 23 |
| 64-128k | 4512 | 23 |
| 128-256k | 3290 | 10 |
| 256-512k | 4824 | 6 |
| >= 512k | 1031 | 10 |

## Decisions on logged steps (non-exploratory)

Share of logged decisions where the policy picks a worker in a different table cell than the behavior did.

| algorithm | differs from behavior |
|---|---|
| model_based_vi | 6.4% |
| monte_carlo | 7.5% |
| sarsa | 7.1% |
| q_learning | 6.7% |

Pairwise: share of decisions in a different cell.

| | model_based_vi | monte_carlo | sarsa | q_learning |
|---|---|---|---|---|
| model_based_vi | 0.0% | 4.0% | 2.4% | 1.7% |
| monte_carlo | 4.0% | 0.0% | 5.3% | 4.5% |
| sarsa | 2.4% | 5.3% | 0.0% | 1.0% |
| q_learning | 1.7% | 4.5% | 1.0% | 0.0% |

## Q tables (seconds of discounted TTFT; higher is better), busiest common state first

State 1 (145436 steps). Rows: actions with >= 20 visits.

| action | visits | model_based_vi | monte_carlo | sarsa | q_learning |
|---|---|---|---|---|---|
| u 1-4k, L 0-0.001k | 54280 | -1.810 | -1.926 | -1.970 | -1.768 |
| u 0-1k, L 0-0.001k | 35169 | -1.779 | -1.925 | -1.944 | -1.739 |
| u 4-16k, L 0-0.001k | 21902 | -1.943 | -2.044 | -2.137 | -1.919 |
| u 1-4k, L 0.001-8k | 8555 | -1.862 | -1.974 | -2.075 | -1.846 |
| u 16-64k, L 0-0.001k | 8265 | -2.679 | -2.778 | -2.909 | -2.651 |
| u 0-1k, L 0.001-8k | 5205 | -1.831 | -1.923 | -2.023 | -1.807 |
| u 4-16k, L 0.001-8k | 3407 | -1.988 | -2.106 | -2.194 | -1.976 |
| u 1-4k, L 8-32k | 2863 | -2.140 | -2.283 | -2.295 | -2.090 |
| u >=64k, L 0-0.001k | 1967 | -4.712 | -5.067 | -4.887 | -4.554 |
| u 0-1k, L 8-32k | 1562 | -2.104 | -2.202 | -2.282 | -2.057 |
| u 4-16k, L 8-32k | 1113 | -2.292 | -2.437 | -2.509 | -2.289 |
| u 16-64k, L 0.001-8k | 670 | -2.538 | -2.611 | -2.770 | -2.553 |
| u 16-64k, L 8-32k | 235 | -2.954 | -3.070 | -3.040 | -2.810 |
| u >=64k, L 0.001-8k | 180 | -5.153 | -5.739 | -5.142 | -4.862 |
| u >=64k, L 8-32k | 63 | -5.999 | -6.548 | -5.924 | -5.596 |

State 2 (101723 steps). Rows: actions with >= 20 visits.

| action | visits | model_based_vi | monte_carlo | sarsa | q_learning |
|---|---|---|---|---|---|
| u 1-4k, L 0-0.001k | 33239 | -2.186 | -2.339 | -2.384 | -2.124 |
| u 0-1k, L 0-0.001k | 20833 | -2.152 | -2.369 | -2.346 | -2.092 |
| u 4-16k, L 0-0.001k | 14847 | -2.328 | -2.480 | -2.502 | -2.248 |
| u 16-64k, L 0-0.001k | 8240 | -3.048 | -3.296 | -3.246 | -2.938 |
| u 1-4k, L 0.001-8k | 4533 | -2.236 | -2.389 | -2.435 | -2.183 |
| u 1-4k, L 8-32k | 3928 | -2.552 | -2.649 | -2.867 | -2.599 |
| u 0-1k, L 0.001-8k | 2708 | -2.204 | -2.401 | -2.414 | -2.123 |
| u 1-4k, L 32-128k | 2463 | -3.282 | -3.534 | -3.526 | -3.264 |
| u 0-1k, L 8-32k | 2064 | -2.504 | -2.620 | -2.751 | -2.478 |
| u 4-16k, L 0.001-8k | 2031 | -2.380 | -2.515 | -2.640 | -2.349 |
| u 4-16k, L 8-32k | 1696 | -2.689 | -2.830 | -2.935 | -2.661 |
| u >=64k, L 0-0.001k | 1520 | -5.187 | -5.538 | -5.351 | -5.031 |
| u 0-1k, L 32-128k | 1359 | -3.220 | -3.416 | -3.426 | -3.156 |
| u 4-16k, L 32-128k | 876 | -3.401 | -3.650 | -3.595 | -3.327 |
| u 16-64k, L 0.001-8k | 552 | -2.904 | -3.109 | -3.091 | -2.810 |
| u 16-64k, L 8-32k | 421 | -3.246 | -3.422 | -3.498 | -3.235 |
| u 16-64k, L 32-128k | 151 | -4.009 | -4.211 | -3.891 | -3.668 |
| u >=64k, L 0.001-8k | 107 | -5.439 | -5.581 | -5.182 | -4.938 |
| u >=64k, L 8-32k | 93 | -5.763 | -5.932 | -5.481 | -5.223 |
| u >=64k, L 32-128k | 62 | -6.942 | -7.273 | -6.685 | -6.369 |

State 0 (58818 steps). Rows: actions with >= 20 visits.

| action | visits | model_based_vi | monte_carlo | sarsa | q_learning |
|---|---|---|---|---|---|
| u 1-4k, L 0-0.001k | 26415 | -1.797 | -1.895 | -1.956 | -1.740 |
| u 0-1k, L 0-0.001k | 17917 | -1.763 | -1.901 | -1.918 | -1.694 |
| u 4-16k, L 0-0.001k | 10177 | -1.915 | -2.017 | -2.129 | -1.903 |
| u 16-64k, L 0-0.001k | 3413 | -2.638 | -2.774 | -2.899 | -2.644 |
| u >=64k, L 0-0.001k | 878 | -4.678 | -5.060 | -4.890 | -4.599 |

