# Routing as an MDP: four RL algorithms from the course

`scripts/mdp_worker.py` learns prefill routing policies offline from simulator logs with the four algorithms of the course's reinforcement-learning lecture: model-based value iteration, model-free Monte Carlo, SARSA and Q-learning. Each learned Q table is compiled into the `cs221-learned-cost` plugin's ReLU network (an exact table lookup) and replayed on the test sessions.

This file covers the project's second scenario, AgentX. The same study on the primary scenario, the Mooncake tool-agent trace, is in [../mooncake/README.md](../mooncake/README.md).

Setup (all rounds):

- **Data.** `logs/`: 96 replays of the AgentX training sessions at 8P/6D with 512 concurrent sessions. The behavior policy is Dynamo's default cost with progress-aware load, ε-greedy with ε = 0.01. Steady state only (arrivals from 300 s on): 365k routing decisions.
- **Exploration is expensive here.** A random worker rarely holds the session's prefix, so each random pick recomputes about 100k+ tokens. On training seed 0, steady mean TTFT is 0.32 s at ε = 0, 0.42 s at 0.01, 0.75 s at 0.02, 1.97 s at 0.05 and 43 s at 0.2 (collapse). The data therefore covers little beyond the default router's own choices.
- **Evaluation.** 16 test seeds, the same as `results/c256/steady_screen/hiconc_l512_8p6d`. Each number is the change against Dynamo's built-in KV router on the same seed, averaged over seeds.

## Rounds

Values are mean TTFT change vs the built-in router. Rounds 3 and 4 also count requests that never got a first token, scored as waiting until the end of the run. For reference, the behavior policy without exploration ("baseline") scores −28.5% (−22.0% counting unfinished requests).

| Round | Folder | MDP | Model-based VI | Monte Carlo | SARSA | Q-learning |
|---|---|---|---|---|---|---|
| 1 | `v1_coarse/` | Cluster: state = mean queued prefill (4 buckets up to ≥64k); action = picked worker's (uncached, queue) cell; reward = −TTFT | +293% | +272% | +306% | +319% |
| 2 | `global/` | Same, mean-queue buckets up to ≥512k (code: `global/mdp_worker_global.py`) | +118% | +720% | +13,528% (req/s −34%) | +740% |
| 3 | `coarse_n/` | Per worker: state = worker's queued prefill × requests in prefill (≥5 is the top bucket); reward = holding cost | +1,735% (6% of requests never finish) | +132% | +29,355% (none finish) | +26,036% (90% never finish) |
| 4 | `fit/`, `eval/` | Per worker, request buckets up to ≥40 (the current script) | +492% | +622% | +3,405% | +3,402% |

No learned policy beats the default router in any round. The closest are model-based VI in round 2 (p50 +3.5%) and Monte Carlo in round 3.

## Why the learned policies lose

- **Coverage.** Because exploration is so costly, the data barely shows what happens off the default router's path. Off-policy estimates (Q-learning, value iteration) then rest on few samples exactly where they disagree with the behavior.
- **Aliasing breaks the Markov property.**
  - Round 1: with a top pressure bucket of ≥64k, the state could not show that recomputing raises pressure further. Every policy recomputed its way into overload.
  - Round 3: with a top bucket of ≥5 requests, one more request on a hot worker (the default router builds workers with 5 to 54) left the state unchanged. Bootstrapping methods priced it at one step of holding and kept feeding that worker until requests stopped finishing. Monte Carlo uses real returns and did not.
- **Hidden cache state.** The per-worker MDP has no term for the session's cached prefix. It cannot see that moving a request off its cached worker costs the session's later turns their cache hits. With fine buckets (round 4), all four policies move requests away far too often: uncached tokens per request are 14.7k to 40.4k, against 8.8k for the default router and 6.6k for the baseline.
- **Optimistic start in online TD.** The lecture's SARSA and Q-learning start Q at 0, which here means "no cost". Rare cells (a loaded worker taking a request) get their first updates while the values they bootstrap on are still near 0. With step size 1/n those early targets keep a large weight, so SARSA and Q-learning price a loaded worker as cheap (marginal cost down to −10 s, against +6 to +10 s from Monte Carlo; `fit/fit.md`). This is why they were the worst in rounds 2–4.

The same study on the Mooncake tool-agent trace (18P/12D, `scripts/mdp_mooncake.py`, 192 behavior replays, discount 0.995; results in `../mooncake/toolagent/18p12d/mdp/` and, with the worker's cache lead added to the state, `../mooncake/toolagent/18p12d/mdp_cache/`) gives the same picture: all four policies lose to the built-in router at every stable load, with or without the cache lead. `../mooncake/README.md` has the numbers and the diagnosis.

Each round's `fit/fit.md` has the visit counts, the agreement with the behavior on logged decisions, and the learned cost tables. `eval/eval.md` has the full metric table.
