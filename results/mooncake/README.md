# Mooncake tool-agent trace: learned vs hand-tuned routing at a balanced topology

This is the project's primary scenario; the second, AgentX agentic-coding sessions, is listed in the Scenarios section of [../../README.md](../../README.md). All numbers come from deterministic Dynamo offline replay (mocker engines, default timing model) on the Mooncake FAST'25 tool-agent trace. Requests 0–8,000 are for training and topology choice. The held-out windows start at requests 12,000, 14,000, 16,000, 18,000 and 19,608, with 4,000 requests each. Lower TTFT is better.

## Topology: 18 prefill / 12 decode workers

A split is balanced when the prefill pool and the decode pool run out of capacity at about the same arrival rate. `topology/TOPOLOGY.md` sweeps splits of 30 workers with Dynamo's default router on the training windows. For each split it finds the highest arrival rate at which TTFT stays flat over the window, and which side of TTFT grows just past that rate.

| split | highest stable rate | side that grows first |
|---|---|---|
| 16P/14D | 24x | prefill |
| 17P/13D | 25x | prefill |
| **18P/12D** | **27x** | prefill |
| 19P/11D | 26x | both |
| 20P/10D (earlier runs) | 22x | decode |
| 22P/8D | 16x | decode |

18P/12D sustains the highest rate. Moving one more worker to prefill makes decode admission the limit. The loads below are fractions of its capacity: 16x, 20x, 24x and 27x are about 60%, 75%, 90% and 100%. At 30x, arrivals exceed capacity: the default router's TTFT grows 3.8x from the first to the last fifth of the window, so 30x numbers depend on the window length.

## Policies

| name | what it is |
|---|---|
| `kv_default` | Dynamo's built-in KV-aware router |
| `two_tier` | Dynamo's `dynamo-two-tier-cost-fn` plugin |
| `progress` | `router_prefill_load_model: ais`: the router decays in-flight prefill with the engine timing model instead of counting all its tokens until it finishes |
| `progress_queue_wspt` | `progress` plus the router queue (busy threshold 0.25) in WSPT order: fewest uncached tokens first |
| `progress_queue_wspt_bypass64k` | the same, with requests of 64k+ uncached tokens exempt from the queue (patched worktree only) |
| `learned` | the MLP TTFT model as worker selector (`train/`: 4 aggregation rounds at 20x, last round exported) |
| `learned_progress`, `learned_progress_queue_wspt` | the same model with those router settings |
| `learned_in_system` | the same pipeline, but collection and training run inside `progress_queue_wspt` (`train_in_system/`); its target is TTFT after leaving the router queue |
| `mdp_*` | the per-worker MDP of `scripts/mdp_worker.py`, learned with the course's four RL algorithms from 192 logged replays of the training windows, discount 0.995 per decision (`scripts/mdp_mooncake.py`, `18p12d/mdp/`); each Q table is compiled into the plugin and runs with progress-aware load |
| `mdp_cache_*` | the same, with the worker's cache lead for the request added to the state: its cached prompt tokens minus the most any other worker holds, in 7 buckets (`18p12d/mdp_cache/`) |

## Results

Change against `kv_default` in the same window, averaged over the 5 windows (`screen/SCREEN.md` has every window).

Mean TTFT:

| policy | 16x | 20x | 24x | 27x | 30x (overload) |
|---|---|---|---|---|---|
| `kv_default` (ms) | 175 | 223 | 331 | 735 | 1683 |
| `two_tier` | +26.0% | +20.2% | +11.6% | −24.4% | −38.9% |
| `progress` | −6.4% | −13.8% | −19.2% | −38.2% | −23.7% |
| `progress_queue_wspt` | −8.1% | −18.6% | −35.3% | −62.5% | −79.6% |
| `progress_queue_wspt_bypass64k` | −8.7% | −18.9% | −34.9% | −61.6% | −77.2% |
| `learned` | +3.0% | −5.4% | −12.3% | −29.2% | +7.8% |
| `learned_progress` | +1.1% | −10.1% | −23.1% | −48.0% | −8.7% |
| `learned_progress_queue_wspt` | −0.5% | −14.7% | −34.0% | −63.2% | −78.0% |
| `learned_in_system` | −6.3% | −18.1% | −34.9% | −61.5% | −76.3% |
| `mdp_model_based_vi` | +25.1% | +33.2% | +45.6% | +44.7% | +3.7% |
| `mdp_monte_carlo` | +36.0% | +101.7% | +223.4% | +95.6% | +6.1% |
| `mdp_sarsa` | +605.2% | +520.3% | +356.2% | +121.5% | +23.3% |
| `mdp_q_learning` | +584.6% | +486.1% | +340.5% | +125.4% | +37.0% |
| `mdp_cache_model_based_vi` | +50.7% | +44.5% | +86.7% | +67.1% | +3.1% |
| `mdp_cache_monte_carlo` | +10.1% | +31.0% | +133.9% | +80.9% | +2.3% |
| `mdp_cache_sarsa` | +671.3% | +521.2% | +334.9% | +110.5% | +18.4% |
| `mdp_cache_q_learning` | +628.3% | +495.6% | +329.7% | +109.3% | +19.0% |

p90 TTFT:

| policy | 16x | 20x | 24x | 27x | 30x (overload) |
|---|---|---|---|---|---|
| `kv_default` (ms) | 338 | 419 | 627 | 1165 | 2510 |
| `progress` | −8.6% | −16.4% | −20.2% | −32.9% | −30.3% |
| `progress_queue_wspt` | −9.5% | −21.2% | −39.6% | −61.0% | −79.9% |
| `learned` | −3.8% | −7.7% | −11.8% | −19.0% | +16.1% |
| `learned_in_system` | −9.6% | −21.2% | −38.5% | −59.0% | −72.6% |

p99 TTFT:

| policy | 16x | 20x | 24x | 27x | 30x (overload) |
|---|---|---|---|---|---|
| `kv_default` (ms) | 1051 | 1098 | 1225 | 1741 | 3028 |
| `progress` | −0.3% | −3.3% | −6.6% | −21.6% | −23.6% |
| `progress_queue_wspt` | −1.0% | −0.7% | −0.8% | +1.5% | −10.5% |
| `learned` | +0.3% | −2.5% | −5.8% | −16.0% | +30.6% |
| `learned_in_system` | −0.7% | −0.3% | −1.6% | +2.2% | +7.7% |

## Reading

- The learned selector beats the built-in router from 20x up (mean TTFT −5% to −29%), but loses at 16x (+3%) and past capacity (+8% at 30x).
- Progress-aware prefill load, a single router setting, beats the learned selector at every load.
- The router queue with WSPT order gives the largest gains (−19% to −63% at 20x–27x). The queue decides when, and in which order, requests are routed; a worker selector only decides where. WSPT helps mean and p90 but not p99, because long requests wait behind short ones.
- Trained inside that system, the learned selector ties it: 0.4 to 1.8 points worse in mean TTFT at 16x–27x. On the pipeline's own test slice, all four training rounds also lose, by 0.6 to 6.5 points (`train_in_system/REPORT.md`).
- The queue bypass for large requests, built for AgentX, does not help here.
- The per-worker MDP policies lose to the built-in router at every load up to capacity, with or without the worker's cache lead in the state. Without it, value iteration comes closest (+25% to +46% mean TTFT at 16x–27x), then Monte Carlo (+36% to +223%); SARSA and Q-learning are far behind (+122% to +605%). The cache lead helps Monte Carlo (+10% to +134%) and hurts value iteration (+45% to +87%); SARSA and Q-learning stay at +109% to +671%. At 30x, past capacity, they are 2% to 37% slower than the built-in router and far behind progress-aware load (−24%).
- Where they go wrong (`18p12d/mdp/diagnose.md`: one held-out window at 20x, decisions logged and checked against the evaluation). The built-in cost sends 0.1% of requests to a worker with 32k+ tokens of queued prefill; value iteration and Monte Carlo send 5.5% to 9.6%, SARSA and Q-learning 68% to 87%, mostly while an idle worker is free. When one worker holds more of the prompt than any other (about 14% of requests), the built-in cost picks it 53% of the time, value iteration also 53% (43% with the cache lead), Monte Carlo 15% (31% with it), SARSA and Q-learning 1% to 19%. Value iteration without the cache lead keeps the built-in cost's cache choices (0.30k uncached tokens over the best candidate, against 0.33k), so its loss comes from where it sends load.
- Why. The state describes one worker, and three effects follow, each checked in `diagnose.md`. (1) Cost lands on other workers: after an idle worker takes a request with 4–8k uncached tokens instead of under 0.5k, its own holding over the next 200 decisions rises 0.03 s and the cluster's 1.3 s, because the router sends the next requests elsewhere. (2) The Monte Carlo estimates are confounded: the built-in cost feeds a loaded worker only when the whole cluster is loaded. For a small request on a worker with 16–32k queued prefill and 3 requests in prefill, greedy decisions give 3.1 s and exploratory ones (a worker picked at random) 0.19 s; the table mixes the two by how often the built-in cost picks that state, so a worker with one long request (32–64k queued) looks cheaper (1.04 s) than one with three short ones (2.26 s). (3) Value iteration's routing justifies itself: a small request moves a worker with 32–64k queued prefill from one request in prefill to two. Under the logged routing the estimated model prices that at +0.43 s; under value iteration's own routing, which feeds such workers at 60% of steps and never feeds the ones with two requests (0.0%), the same model prices it at −0.018 s. A worker that declines is fed the next request anyway, and the wait the request would have avoided elsewhere is in no worker's reward. Two such busy states have nearly equal costs, so the routing alternates between them and value iteration never converges: from sweep 580 on, 28,071 of 768,000 logged picks flip at every recomputation, and the table after 20,000 sweeps is used. With the cache lead it converges (3,210 sweeps).
- The cache lead tells the table one thing about the other workers, whether this one holds more of the prompt, but nothing about their load, so none of the three effects goes away.
- An earlier version of these rows used discount 0.98 instead of 0.995 (a default argument in `scripts/mdp_worker.py` kept AgentX's value) and 48 replays instead of 192.

## Where the misses come from (3C)

`scripts/mooncake_miss_breakdown.py` splits every request's prompt tokens into local hit, conflict (cached on another prefill worker when the router chose), capacity (computed earlier in the window, cached nowhere now) and compulsory (new content), the same rule as AgentX's `scripts/miss_breakdown.py`, with the trace's 512-token block hashes. Full table: `toolagent/18p12d/miss_breakdown/breakdown.md`. Mean TTFT equals the screen's in all 60 runs.

Thousands of tokens per request, mean over the five held-out windows:

| load | router | conflict | capacity | compulsory | recomputed | mean TTFT |
|---|---|---|---|---|---|---|
| 20x | `kv_default` | 0.43 | 0.01 | 4.03 | 4.47 | 223 ms |
| 20x | `progress_queue_wspt` | 0.28 | 0.01 | 4.03 | 4.32 | 181 ms |
| 27x | `kv_default` | 0.51 | 0.04 | 4.03 | 4.58 | 735 ms |
| 27x | `progress` | 0.33 | 0.02 | 4.03 | 4.38 | 450 ms |
| 27x | `progress_queue_wspt` | 0.36 | 0.05 | 4.03 | 4.43 | 270 ms |

- About 88% of the recomputed tokens are compulsory; conflict is 8-11% at every load (9-13% without each window's first 1,000 requests, when caches are still cold).
- The routing settings barely change the misses: at 27x, progress-aware load removes about 4% of the recomputed tokens, yet mean TTFT falls 38%; the queue leaves them about the same and TTFT falls 63%. On Mooncake the gain comes from load and queueing near capacity. On AgentX at 8P/6D, conflict is 38% of the recomputed tokens and the improved router removes 70% of it, so there the gain comes through misses.

## Replay determinism

Until 2026-12-05, the `cs221-learned-cost` plugin broke ties in the order in which the router passes candidates. That order comes from a hash map and changes from process to process, so learned-policy replays of the same configuration varied by about ±2% in mean TTFT. The plugin now sums, breaks ties and explores in worker-id order. Two screens run one after the other gave identical numbers for every policy except `two_tier`, which is Dynamo's own plugin and still varies by about ±1%.

## Files and commands

| path | contents |
|---|---|
| `toolagent/topology/` | split sweep: `TOPOLOGY.md`, `results.json` |
| `toolagent/18p12d/train/` | learned selector trained with default router settings: `REPORT.md`, `model.json`, decision logs |
| `toolagent/18p12d/train_in_system/` | learned selector trained inside `progress_queue_wspt` |
| `toolagent/18p12d/screen/` | held-out comparison: `SCREEN.md` (all windows and loads), `results.json` |
| `toolagent/18p12d/mdp/` | per-worker MDP: behavior logs, `fit/fit.md` (visits, learned costs), `eval/eval.md`, `diagnose.md` (where the policies route; coupling, confounding and value iteration checks) |
| `toolagent/18p12d/mdp_cache/` | the same with the cache lead in the state: `fit/fit.md`, `eval/eval.md` |
| `toolagent/18p12d/miss_breakdown/` | 3C miss breakdown: `breakdown.md`, `breakdown.json`, per-run records |
| `toolagent/windows/` | the held-out trace windows |

```bash
python scripts/mooncake_topology.py --trace toolagent --total 30 --prefill 8 10 12 14 16 17 18 19 20 22 24 --speeds $(seq 8 32)
python -m kvroute.cli pipeline --trace toolagent_trace.jsonl --out results/mooncake/toolagent/18p12d/train \
  --prefill 18 --decode 12 --speed 20 --train-n 8000 --test-n 8000 --rounds 4 --eval-speeds 16 20 24 27
python -m kvroute.cli pipeline --trace toolagent_trace.jsonl --out results/mooncake/toolagent/18p12d/train_in_system \
  --prefill 18 --decode 12 --speed 20 --train-n 8000 --test-n 8000 --rounds 4 --eval-speeds 16 20 24 27 \
  --router-kwargs '{"router_prefill_load_model": "ais", "router_queue_threshold": 0.25, "router_queue_policy": "wspt"}'
python scripts/mooncake_screen.py --trace toolagent
python scripts/mdp_mooncake.py collect && python scripts/mdp_mooncake.py fit && python scripts/mdp_mooncake.py evaluate
python scripts/mdp_mooncake.py fit --variant cache && python scripts/mdp_mooncake.py evaluate --variant cache
python scripts/mdp_mooncake.py diagnose
```
