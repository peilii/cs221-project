# Per-worker MDP on Mooncake: diagnostics

## Cost that lands on other workers (behavior logs, 192 replays)

After an idle worker takes a request (greedy decisions): requests the same worker gets and holding (seconds, undiscounted) over the next 200 decisions.

| uncached | decisions | requests to the same worker | that worker's holding | whole cluster's holding |
|---|---|---|---|---|
| <0.5k | 63749 | 12.80 | 1.868 | 34.37 |
| 0.5-1k | 60059 | 12.50 | 1.834 | 34.46 |
| 1-2k | 27367 | 12.23 | 1.827 | 34.78 |
| 2-4k | 12417 | 11.98 | 1.838 | 35.40 |
| 4-8k | 20383 | 11.88 | 1.901 | 35.65 |
| 8-16k | 18414 | 10.88 | 1.975 | 37.10 |
| 16-32k | 13571 | 9.51 | 1.977 | 36.28 |
| 32-64k | 4563 | 7.03 | 2.106 | 35.76 |
| >=64k | 2402 | 2.38 | 2.614 | 37.74 |

## Confounding of the Monte Carlo estimates

Marginal cost Q(s, NONE) - Q(s, accept) of a request with < 1k uncached tokens (discounted seconds of holding, gamma 0.995), ± standard error, accepted requests in brackets.

| worker state | all decisions (as fitted) | greedy decisions | exploratory decisions |
|---|---|---|---|
| L idle, n 0 | 0.083 ± 0.002 (135742) | 0.089 ± 0.002 (131687) | -0.073 ± 0.011 (4055) |
| L <2k, n 1 | 0.242 ± 0.003 (64259) | 0.259 ± 0.004 (59980) | 0.012 ± 0.012 (4279) |
| L 16-32k, n 3 | 2.262 ± 0.048 (3370) | 3.137 ± 0.055 (2364) | 0.191 ± 0.056 (1006) |
| L 8-16k, n 6-7 | 1.419 ± 0.023 (6718) | 1.502 ± 0.024 (6331) | 0.156 ± 0.089 (387) |
| L 32-64k, n 1 | 1.036 ± 0.058 (1503) | 4.132 ± 0.285 (184) | 0.603 ± 0.040 (1319) |
| L 32-64k, n 4 | 3.583 ± 0.126 (1018) | 5.490 ± 0.134 (632) | 0.401 ± 0.148 (386) |

## Value iteration's own routing (state without the cache lead)

The greedy routing repeats with period 2 from sweep 580: 28071 of 768000 logged picks change at every recomputation. VI's routing below is the phase before the repeat.

A request with < 0.5k uncached tokens moves a worker in L 32-64k, n 1 to L 32-64k, n 2 (probability 0.99); without it the worker stays in L 32-64k, n 1 (0.98). Workers with 32-64k queued prefill, in the same estimated model, under the logged routing (the default cost with 10% exploration) and under VI's routing: share of worker-steps that accept a request, and V(s) (discounted seconds of holding, negative).

| state | accepts: logged routing | accepts: VI's routing | V: logged routing | V: VI's routing |
|---|---|---|---|---|
| L 32-64k, n 1 | 0.006 | 0.595 | -2.203 | -1.436 |
| L 32-64k, n 2 | 0.007 | 0.000 | -2.628 | -1.404 |
| L 32-64k, n 3 | 0.009 | 0.028 | -3.004 | -1.989 |
| L 32-64k, n 4 | 0.013 | 0.381 | -3.399 | -2.134 |
| L 32-64k, n 5 | 0.018 | 0.001 | -3.874 | -2.107 |
| L 32-64k, n 6-7 | 0.025 | 0.008 | -4.509 | -2.535 |
| L 32-64k, n 8-9 | 0.034 | 0.001 | -5.584 | -2.981 |
| L 32-64k, n 10-12 | 0.044 | 0.001 | -6.814 | -3.767 |

Marginal cost q(s, NONE) - q(s, accept) of a request with < 0.5k uncached tokens (discounted seconds):

| state | logged routing | VI's routing |
|---|---|---|
| L 32-64k, n 1 | +0.428 | -0.0177 |
| L 32-64k, n 4 | +0.479 | -0.0184 |

## Where the policies send requests (20x, held-out window 16000)

Busy: at least 32k tokens of queued prefill. Idle: no queued prefill and no request in prefill. A unique cache holder is a worker that holds more of the prompt than any other.

| policy | mean TTFT (ms) | same as the evaluation | to a busy worker | to a busy worker while one was idle | unique cache holder exists | ... and the policy picked it | uncached tokens over the best candidate (k) |
|---|---|---|---|---|---|---|---|
| baseline | 202.9 | True | 0.1% | 0.0% | 14.5% | 53.1% | 0.33 |
| mdp_model_based_vi | 331.9 | True | 8.3% | 3.1% | 14.6% | 52.8% | 0.30 |
| mdp_monte_carlo | 407.7 | True | 9.6% | 2.4% | 13.8% | 15.1% | 1.06 |
| mdp_sarsa | 1378.8 | True | 76.1% | 69.5% | 13.8% | 18.8% | 0.99 |
| mdp_q_learning | 1312.2 | True | 67.9% | 37.9% | 13.7% | 18.3% | 1.02 |
| mdp_cache_model_based_vi | 326.7 | True | 8.6% | 4.4% | 14.3% | 43.1% | 0.48 |
| mdp_cache_monte_carlo | 296.7 | True | 5.5% | 0.3% | 14.0% | 31.4% | 0.84 |
| mdp_cache_sarsa | 1390.8 | True | 86.9% | 74.5% | 13.2% | 0.8% | 1.28 |
| mdp_cache_q_learning | 1346.8 | True | 83.7% | 68.9% | 13.4% | 3.9% | 1.21 |
