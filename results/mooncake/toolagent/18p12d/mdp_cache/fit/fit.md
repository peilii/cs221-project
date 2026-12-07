# Routing as a per-worker MDP: four RL algorithms on the same logged experience

Data: 192 replays of the Mooncake tool-agent training windows (starts [0, 4000], 4000 requests each) at 18P/12D, loads ['16x', '20x', '24x', '27x'], seeds 0-23, behavior = Dynamo default cost + progress-aware load with epsilon 0.1; 768000 decisions x 18 workers (10.0% exploratory). Local states 756 (queued prefill x requests in prefill x cache lead), actions 10 (uncached bucket of an accepted request, or NONE), gamma 0.995 per decision. Routing only uses (state, uncached) cells with >= 20 visits. Bucket edges: uncached [0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0]k, queued prefill [0.001, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0]k, requests [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 13.0, 16.0, 20.0], cache lead [-8.0, -2.0, -0.001, 0.001, 2.0, 8.0]k.

Compiled plugin network vs table on 82368 logged candidates: max |cost difference| 0.00e+00.
Model-based value iteration: 3210 sweeps, last change 9.6e-11, greedy routing stable.

## Visits per local state (the 30 busiest of 645 visited)

| state | worker-decisions | accepted | accepted by uncached bucket (<0.5k, 0.5-1k, 1-2k, 2-4k, 4-8k, 8-16k, 16-32k, 32-64k, >=64k) |
|---|---|---|---|
| L <2k, n 1, cache tied best | 1243955 | 92760 | 29024 / 28702 / 10557 / 4501 / 6558 / 6182 / 4595 / 1546 / 1095 |
| L idle, n 0, cache tied best | 1234279 | 216652 | 66978 / 60159 / 25638 / 10839 / 18437 / 15717 / 12079 / 4328 / 2477 |
| L 8-16k, n 1, cache tied best | 646526 | 6106 | 1811 / 1697 / 694 / 325 / 491 / 533 / 368 / 113 / 74 |
| L 16-32k, n 1, cache tied best | 564413 | 4061 | 1278 / 1102 / 442 / 208 / 325 / 349 / 233 / 77 / 47 |
| L 16-32k, n 2, cache tied best | 502203 | 4839 | 1478 / 1280 / 583 / 256 / 373 / 409 / 306 / 100 / 54 |
| L 8-16k, n 2, cache tied best | 490566 | 7556 | 2324 / 2121 / 804 / 373 / 609 / 621 / 462 / 165 / 77 |
| L 4-8k, n 1, cache tied best | 444999 | 6563 | 1867 / 1786 / 718 / 326 / 520 / 615 / 520 / 125 / 86 |
| L 32-64k, n 1, cache tied best | 385440 | 2312 | 715 / 647 / 221 / 123 / 200 / 179 / 140 / 56 / 31 |
| L 32-64k, n 2, cache tied best | 325859 | 2097 | 617 / 589 / 232 / 117 / 181 / 161 / 130 / 46 / 24 |
| L 16-32k, n 3, cache tied best | 314598 | 4874 | 1549 / 1322 / 507 / 270 / 334 / 417 / 334 / 76 / 65 |
| L <2k, n 2, cache tied best | 312298 | 43364 | 13893 / 13327 / 4853 / 2155 / 3039 / 2931 / 2118 / 629 / 419 |
| L 8-16k, n 3, cache tied best | 265769 | 7432 | 2353 / 2059 / 817 / 391 / 544 / 603 / 460 / 136 / 69 |
| L 4-8k, n 2, cache tied best | 246120 | 7791 | 2367 / 2135 / 838 / 364 / 587 / 704 / 535 / 154 / 107 |
| L 2-4k, n 1, cache tied best | 245504 | 5417 | 1510 / 1549 / 607 / 243 / 471 / 400 / 430 / 132 / 75 |
| L 32-64k, n 3, cache tied best | 198800 | 1717 | 502 / 441 / 218 / 99 / 128 / 144 / 121 / 45 / 19 |
| L 64-128k, n 1, cache tied best | 195168 | 1067 | 309 / 263 / 125 / 60 / 100 / 88 / 87 / 21 / 14 |
| L 16-32k, n 4, cache tied best | 194035 | 5077 | 1589 / 1380 / 527 / 273 / 417 / 398 / 333 / 99 / 61 |
| L 16-32k, n 6-7, cache tied best | 181760 | 9615 | 3024 / 2778 / 987 / 558 / 668 / 753 / 559 / 154 / 134 |
| L 64-128k, n 2, cache tied best | 167688 | 959 | 304 / 263 / 111 / 71 / 69 / 72 / 48 / 14 / 7 |
| L idle, n 0, cache behind 2-8k | 164268 | 6105 | 0 / 0 / 0 / 1325 / 2753 / 1475 / 540 / 12 / 0 |
| L 8-16k, n 4, cache tied best | 148306 | 6804 | 2149 / 1970 / 719 / 330 / 530 / 539 / 369 / 118 / 80 |
| L 32-64k, n 6-7, cache tied best | 136539 | 3480 | 1062 / 963 / 345 / 219 / 265 / 271 / 234 / 95 / 26 |
| L <2k, n 1, cache behind 2-8k | 135843 | 3596 | 0 / 0 / 0 / 889 / 1620 / 771 / 286 / 30 / 0 |
| L 16-32k, n 5, cache tied best | 134879 | 5109 | 1669 / 1384 / 505 / 262 / 374 / 459 / 304 / 94 / 58 |
| L 32-64k, n 4, cache tied best | 126549 | 1560 | 496 / 395 / 166 / 90 / 130 / 145 / 96 / 28 / 14 |
| L 2-4k, n 2, cache tied best | 124180 | 7291 | 2105 / 2184 / 820 / 380 / 559 / 553 / 455 / 137 / 98 |
| L 32-64k, n 10-12, cache tied best | 121859 | 5444 | 1747 / 1554 / 566 / 316 / 446 / 370 / 294 / 100 / 51 |
| L 4-8k, n 3, cache tied best | 119057 | 7249 | 2280 / 2008 / 776 / 337 / 568 / 618 / 468 / 100 / 94 |
| L 16-32k, n 8-9, cache tied best | 116363 | 8374 | 2691 / 2437 / 932 / 431 / 552 / 588 / 508 / 135 / 100 |
| L 8-16k, n 6-7, cache tied best | 113069 | 10314 | 3346 / 2969 / 1139 / 519 / 773 / 742 / 581 / 150 / 95 |

## Decisions on logged steps (non-exploratory)

Share of logged decisions where the policy sends the request to a worker in a different (state, uncached) cell than the behavior did.

| algorithm | differs from behavior |
|---|---|
| model_based_vi | 77.2% |
| monte_carlo | 48.2% |
| sarsa | 84.8% |
| q_learning | 75.9% |

Pairwise: share of decisions in a different cell.

| | model_based_vi | monte_carlo | sarsa | q_learning |
|---|---|---|---|---|
| model_based_vi | 0.0% | 77.8% | 83.8% | 69.7% |
| monte_carlo | 77.8% | 0.0% | 79.2% | 73.5% |
| sarsa | 83.8% | 79.2% | 0.0% | 47.5% |
| q_learning | 69.7% | 73.5% | 47.5% | 0.0% |

## Marginal cost of routing a request to a worker (discounted seconds of holding; lower is picked)

Cells with the most accepted requests.

| worker state | uncached | accepted | model_based_vi | monte_carlo | sarsa | q_learning |
|---|---|---|---|---|---|---|
| L idle, n 0, cache tied best | <0.5k | 66978 | -0.004 | 0.108 | 0.039 | -0.007 |
| L idle, n 0, cache tied best | 0.5-1k | 60159 | -0.004 | 0.101 | 0.046 | -0.005 |
| L <2k, n 1, cache tied best | <0.5k | 29024 | 0.057 | 0.303 | 0.060 | 0.049 |
| L <2k, n 1, cache tied best | 0.5-1k | 28702 | 0.061 | 0.279 | 0.050 | 0.051 |
| L idle, n 0, cache tied best | 1-2k | 25638 | -0.004 | 0.124 | 0.032 | -0.002 |
| L idle, n 0, cache tied best | 4-8k | 18437 | 0.054 | 0.191 | 0.021 | 0.053 |
| L idle, n 0, cache tied best | 8-16k | 15717 | 0.163 | 0.263 | 0.052 | 0.143 |
| L <2k, n 2, cache tied best | <0.5k | 13893 | 0.023 | 0.377 | 0.012 | 0.058 |
| L <2k, n 2, cache tied best | 0.5-1k | 13327 | 0.033 | 0.337 | -0.003 | 0.063 |
| L idle, n 0, cache tied best | 16-32k | 12079 | 0.378 | 0.288 | 0.117 | 0.306 |
| L idle, n 0, cache tied best | 2-4k | 10839 | 0.100 | 0.144 | -0.029 | 0.091 |
| L <2k, n 1, cache tied best | 1-2k | 10557 | 0.074 | 0.307 | 0.026 | 0.085 |
| L <2k, n 1, cache tied best | 4-8k | 6558 | 0.153 | 0.397 | 0.086 | 0.156 |
| L <2k, n 1, cache tied best | 8-16k | 6182 | 0.365 | 0.374 | 0.159 | 0.276 |
| L <2k, n 3, cache tied best | <0.5k | 6108 | 0.034 | 0.401 | 0.001 | 0.005 |
| L <2k, n 3, cache tied best | 0.5-1k | 5448 | 0.058 | 0.377 | 0.029 | 0.031 |
| L <2k, n 2, cache tied best | 1-2k | 4853 | 0.054 | 0.390 | 0.021 | 0.076 |
| L <2k, n 1, cache tied best | 16-32k | 4595 | 0.633 | 0.451 | 0.305 | 0.539 |
| L <2k, n 1, cache tied best | 2-4k | 4501 | 0.116 | 0.251 | 0.028 | 0.120 |
| L idle, n 0, cache tied best | 32-64k | 4328 | 1.399 | 0.410 | 0.166 | 0.494 |
| L 8-16k, n 6-7, cache tied best | <0.5k | 3346 | 0.122 | 1.469 | 0.119 | 0.092 |
| L 16-32k, n 10-12, cache tied best | <0.5k | 3101 | 0.188 | 2.506 | 0.014 | 0.005 |
| L <2k, n 2, cache tied best | 4-8k | 3039 | 0.165 | 0.406 | 0.113 | 0.177 |
| L 16-32k, n 6-7, cache tied best | <0.5k | 3024 | 0.171 | 2.740 | 0.251 | 0.169 |

## Does the cost of a busy worker rise with its queue?

Marginal cost of a request with 0.5-1k uncached tokens on a worker with 32-64k or 64-128k queued prefill and cache tied best, by requests in prefill (cells with >= 20 accepted requests).

| queued prefill | requests | accepted | model_based_vi | monte_carlo | sarsa | q_learning |
|---|---|---|---|---|---|---|
| 32-64k | 1 | 647 | 0.004 | 0.890 | 0.312 | 0.155 |
| 32-64k | 2 | 589 | -0.006 | 1.656 | 0.171 | 0.172 |
| 32-64k | 3 | 441 | 0.368 | 2.767 | 0.107 | 0.209 |
| 32-64k | 4 | 395 | -0.017 | 3.564 | 0.053 | 0.151 |
| 32-64k | 5 | 459 | 0.542 | 3.909 | 0.191 | 0.232 |
| 32-64k | 6-7 | 963 | 0.197 | 3.950 | 0.226 | 0.247 |
| 32-64k | 8-9 | 1103 | 0.396 | 3.990 | 0.189 | 0.194 |
| 32-64k | 10-12 | 1554 | 0.309 | 3.992 | 0.114 | 0.239 |
| 32-64k | 13-15 | 1336 | 0.378 | 3.866 | 0.160 | 0.268 |
| 32-64k | 16-19 | 1206 | 0.629 | 3.835 | -0.056 | 0.186 |
| 32-64k | >=20 | 1312 | 0.053 | 3.767 | -0.043 | 0.234 |
| 64-128k | 1 | 263 | 0.008 | 1.021 | 0.210 | 0.012 |
| 64-128k | 2 | 263 | 0.426 | 0.903 | 0.014 | -0.010 |
| 64-128k | 3 | 166 | 0.163 | 0.973 | -0.268 | -0.033 |
| 64-128k | 4 | 106 | 0.002 | 0.816 | -0.504 | -0.041 |
| 64-128k | 5 | 56 | 0.342 | 0.689 | -0.425 | -0.077 |
| 64-128k | 6-7 | 84 | 0.176 | 1.097 | -0.540 | -0.050 |
| 64-128k | 8-9 | 46 | 0.332 | 1.582 | -0.570 | -0.099 |
| 64-128k | 10-12 | 52 | 0.297 | 0.577 | -0.634 | -0.142 |
| 64-128k | 13-15 | 21 | 0.356 | 1.589 | -0.827 | -0.205 |

## Does the cost prefer the worker that holds the prefix?

Marginal cost of an accepted request on an idle worker, by the worker's cache lead for it (at the uncached bucket with the most accepted requests in that state).

| cache lead | uncached | accepted | model_based_vi | monte_carlo | sarsa | q_learning |
|---|---|---|---|---|---|---|
| behind >8k | 8-16k | 1585 | 0.162 | 0.286 | 0.025 | 0.147 |
| behind 2-8k | 4-8k | 2753 | 0.053 | 0.050 | 0.010 | 0.049 |
| behind <2k | 1-2k | 2763 | -0.005 | -0.009 | 0.030 | 0.004 |
| tied best | <0.5k | 66978 | -0.004 | 0.108 | 0.039 | -0.007 |
| lead <2k | 0.5-1k | 1463 | -0.004 | -0.034 | 0.152 | 0.022 |
| lead 2-8k | 0.5-1k | 1070 | -0.004 | -0.071 | 0.161 | 0.021 |
| lead >=8k | 0.5-1k | 1851 | -0.004 | -0.079 | 0.164 | 0.022 |
