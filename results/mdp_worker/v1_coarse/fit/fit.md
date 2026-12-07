# Routing MDP: four RL algorithms on the same logged experience

Data: 48 replays of the training sessions at 8P/6D, 512 sessions, behavior = Dynamo default cost + progress-aware load with epsilon 0.01; steady state only: 182096 steps (1.0% exploratory). States 5, actions 25, gamma 0.9, actions need >= 20 visits in a state to be picked.

Compiled plugin network vs table on 26035 logged decisions: max |cost difference| 1.42e-14.

## Visits per state

| state (mean queued prefill) | steps | actions with >= N_MIN visits |
|---|---|---|
| 0-0.001k | 29593 | 5 |
| 0.001-4k | 72671 | 15 |
| 4-16k | 50500 | 20 |
| 16-64k | 22264 | 23 |
| >= 64k | 7068 | 24 |

## Decisions on logged steps (non-exploratory)

Share of logged decisions where the policy picks a worker in a different table cell than the behavior did.

| algorithm | differs from behavior |
|---|---|
| model_based_vi | 6.4% |
| monte_carlo | 7.5% |
| sarsa | 7.1% |
| q_learning | 7.6% |

Pairwise: share of decisions in a different cell.

| | model_based_vi | monte_carlo | sarsa | q_learning |
|---|---|---|---|---|
| model_based_vi | 0.0% | 3.9% | 2.8% | 3.4% |
| monte_carlo | 3.9% | 0.0% | 5.1% | 5.9% |
| sarsa | 2.8% | 5.1% | 0.0% | 2.4% |
| q_learning | 3.4% | 5.9% | 2.4% | 0.0% |

## Q tables (seconds of discounted TTFT; higher is better), busiest common state first

State 1 (72671 steps). Rows: actions with >= 20 visits.

| action | visits | model_based_vi | monte_carlo | sarsa | q_learning |
|---|---|---|---|---|---|
| u 1-4k, L 0-0.001k | 27058 | -1.819 | -1.925 | -1.911 | -1.706 |
| u 0-1k, L 0-0.001k | 17625 | -1.788 | -1.915 | -1.909 | -1.711 |
| u 4-16k, L 0-0.001k | 10920 | -1.953 | -2.037 | -2.007 | -1.800 |
| u 1-4k, L 0.001-8k | 4284 | -1.872 | -1.963 | -1.982 | -1.759 |
| u 16-64k, L 0-0.001k | 4160 | -2.696 | -2.752 | -2.793 | -2.557 |
| u 0-1k, L 0.001-8k | 2637 | -1.841 | -1.893 | -1.959 | -1.727 |
| u 4-16k, L 0.001-8k | 1747 | -1.997 | -2.126 | -2.081 | -1.877 |
| u 1-4k, L 8-32k | 1391 | -2.148 | -2.271 | -2.240 | -2.040 |
| u >=64k, L 0-0.001k | 979 | -4.861 | -5.107 | -4.834 | -4.548 |
| u 0-1k, L 8-32k | 781 | -2.114 | -2.179 | -2.206 | -1.976 |
| u 4-16k, L 8-32k | 537 | -2.298 | -2.517 | -2.369 | -2.157 |
| u 16-64k, L 0.001-8k | 323 | -2.538 | -2.597 | -2.526 | -2.305 |
| u 16-64k, L 8-32k | 113 | -2.974 | -2.995 | -2.754 | -2.551 |
| u >=64k, L 0.001-8k | 86 | -5.349 | -5.716 | -4.957 | -4.704 |
| u >=64k, L 8-32k | 30 | -6.281 | -7.181 | -5.743 | -5.475 |

State 2 (50500 steps). Rows: actions with >= 20 visits.

| action | visits | model_based_vi | monte_carlo | sarsa | q_learning |
|---|---|---|---|---|---|
| u 1-4k, L 0-0.001k | 16588 | -2.219 | -2.334 | -2.322 | -2.054 |
| u 0-1k, L 0-0.001k | 10369 | -2.181 | -2.348 | -2.281 | -2.013 |
| u 4-16k, L 0-0.001k | 7381 | -2.362 | -2.480 | -2.515 | -2.244 |
| u 16-64k, L 0-0.001k | 4028 | -3.140 | -3.293 | -3.188 | -2.892 |
| u 1-4k, L 0.001-8k | 2273 | -2.263 | -2.371 | -2.410 | -2.113 |
| u 1-4k, L 8-32k | 1945 | -2.580 | -2.656 | -2.664 | -2.389 |
| u 0-1k, L 0.001-8k | 1314 | -2.231 | -2.363 | -2.301 | -2.043 |
| u 1-4k, L 32-128k | 1204 | -3.315 | -3.523 | -3.383 | -3.110 |
| u 0-1k, L 8-32k | 1027 | -2.543 | -2.597 | -2.631 | -2.377 |
| u 4-16k, L 0.001-8k | 1008 | -2.423 | -2.492 | -2.556 | -2.274 |
| u 4-16k, L 8-32k | 804 | -2.715 | -2.787 | -2.829 | -2.563 |
| u >=64k, L 0-0.001k | 751 | -5.504 | -5.479 | -5.320 | -4.968 |
| u 0-1k, L 32-128k | 665 | -3.242 | -3.447 | -3.280 | -3.021 |
| u 4-16k, L 32-128k | 437 | -3.433 | -3.655 | -3.468 | -3.190 |
| u 16-64k, L 0.001-8k | 282 | -2.972 | -3.104 | -2.848 | -2.621 |
| u 16-64k, L 8-32k | 219 | -3.276 | -3.436 | -3.155 | -2.927 |
| u 16-64k, L 32-128k | 77 | -4.218 | -4.240 | -3.833 | -3.633 |
| u >=64k, L 0.001-8k | 54 | -5.865 | -5.838 | -5.103 | -4.918 |
| u >=64k, L 8-32k | 45 | -6.052 | -5.579 | -5.131 | -4.964 |
| u >=64k, L 32-128k | 29 | -7.449 | -7.182 | -6.606 | -6.413 |

State 0 (29593 steps). Rows: actions with >= 20 visits.

| action | visits | model_based_vi | monte_carlo | sarsa | q_learning |
|---|---|---|---|---|---|
| u 1-4k, L 0-0.001k | 13305 | -1.806 | -1.876 | -1.879 | -1.678 |
| u 0-1k, L 0-0.001k | 9055 | -1.772 | -1.894 | -1.837 | -1.650 |
| u 4-16k, L 0-0.001k | 5046 | -1.926 | -2.004 | -2.011 | -1.811 |
| u 16-64k, L 0-0.001k | 1748 | -2.651 | -2.757 | -2.902 | -2.609 |
| u >=64k, L 0-0.001k | 431 | -4.772 | -5.088 | -4.638 | -4.370 |

