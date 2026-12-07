# kvroute: learned prefill routing for Dynamo, trained in the replay simulator

CS221 Autumn 2026 project code (Impact track).

The router chooses a prefill worker for every request. A KV-aware router prefers the worker that already caches the longest prefix, which saves prefill work but can pile requests onto a few workers. This code trains a small MLP that predicts each candidate worker's time to first token (TTFT) from routing signals, plugs it into the Dynamo KV router as a worker-selection policy, and compares it with Dynamo's built-in policies in Dynamo's offline replay simulator (mocker engines, no GPUs).

## Scenarios

- **Mooncake tool-agent trace (primary).** Requests from the Mooncake FAST'25 tool-agent trace, replayed at a balanced 18-prefill / 12-decode topology on five held-out 4,000-request windows at 16x to 30x the trace's arrival rate: the topology choice, the learned selector, Dynamo's router settings and the per-worker MDP. [results/mooncake/README.md](results/mooncake/README.md).
- **AgentX agentic-coding sessions (second).** 512 concurrent sessions at 8 prefill / 6 decode workers, in replay (16 seeds, [results/c256/steady_screen/hiconc_l512_8p6d.md](results/c256/steady_screen/hiconc_l512_8p6d.md)) and in 600 s live runs driven by AIPerf's agentx scenario with overrides on mocker engines ([results/live_agentx/SUMMARY.md](results/live_agentx/SUMMARY.md)); also the 3C miss breakdown ([results/c256/miss_breakdown/breakdown.md](results/c256/miss_breakdown/breakdown.md)), the KV-tier screen ([results/c256/offload_screen.md](results/c256/offload_screen.md)), the learned selector ([results/c256/train_steady/RESULT.md](results/c256/train_steady/RESULT.md)) and the MDP study ([results/mdp_worker/README.md](results/mdp_worker/README.md)).

## Layout

| Path | What it is |
|---|---|
| `router-plugin/` | Rust crate `cs221-learned-router`: the `cs221-learned-cost` worker-selection policy (feature extraction, MLP forward pass, optional ε-exploration and decision logging). Linked into the Dynamo Python bindings as the policy catalog. |
| `kvroute/sim.py` | Runs one policy through `dynamo.replay.run_trace_replay` on a 20-prefill / 10-decode mocker topology, summarizes TTFT, throughput, prefix reuse and per-worker load share. Defines the baselines. |
| `kvroute/mlp.py` | Numpy MLP regressor (Adam, squared error on log TTFT) that exports weights in the plugin's YAML format. |
| `kvroute/cli.py` | `pipeline`: slice the trace into train/test segments, collect logged decisions over several rounds, train, evaluate all policies on the held-out segment, write `REPORT.md`. |
| `kvroute/report.py` | Comparison table, plots, permutation feature importance, sample decision explanations. |
| `kvroute/explain.py` | Explains a learned policy: agreement with simple rules, its cached-vs-queued exchange rate, behavior when cache and load disagree, cost contour plot. |
| `kvroute/decisions.py` | Prints each routing decision from a decision log: chosen worker, runner-up, best-cached worker, why (counterfactual cache vs load effect), and what Dynamo's default cost would pick (approximation). |
| `figures/` | TikZ sources of draft diagrams (architecture, learning pipeline, per-worker MDP, MLP) and their shared `style.tex`; the final report does not use them: its Figure 1 is from NVIDIA's Dynamo page and its Figure 2 was drawn by the author. `figures/build.sh` writes them as 400 dpi PNG into `../final/figures/` (needs tectonic and pdftoppm). |
| `kvroute/search.py` | Throughput objective: supervised warm start, then cross-entropy-method policy search over the MLP weights, scored by closed-loop steady-state tokens/s in replay; tuned-Dynamo-default grid baseline; held-out evaluation. |

## Method

1. **Features** per candidate prefill worker, computed inside the router at decision time: request length, cached prefix tokens on that worker, uncached tokens, hit ratio, gap to the best-cached worker, queued prefill tokens, queued prefill tokens relative to the least-loaded worker, active requests.
2. **Data collection** in replay: the plugin routes with the current policy, picks a uniformly random worker with probability ε, and logs every candidate's features. Logged decisions are joined with the per-request TTFT the replay reports.
3. **Model**: an MLP regresses log TTFT on the chosen worker's features. At routing time the policy scores every candidate and picks the lowest predicted TTFT.
4. **Data aggregation**: round 0 explores around a hand-written additive cost (`uncached + queued prefill tokens`); each later round explores around the latest model and retrains on all data so far, so the training data covers the states the learned router itself creates.
5. **Evaluation**: every policy replays a later, held-out segment of the trace.

Baselines: `round_robin`, `least_loaded` (Dynamo `dynamo-sticky-min-load`, which is least-active-requests when requests carry no session ID), `kv_default` (Dynamo's built-in KV-aware cost), `two_tier` (Dynamo `dynamo-two-tier-cost-fn`), and `heuristic` (the additive cost run through this plugin, a check that the plugin reproduces a hand-written policy).

## Setup

Needs a Dynamo checkout whose Python bindings link this plugin.

```bash
DYNAMO=~/workspace/dynamo/cs221-router            # Dynamo checkout (origin/main, 2026-11-19)
# 1. Point the bindings' policy catalog at this crate (lib/bindings/python/Cargo.toml):
#    dynamo-worker-selection-policy-catalog = { package = "cs221-learned-router", path = "<this repo>/router-plugin", optional = true }
#    and make router-plugin/Cargo.toml's dynamo-kv-router path point at $DYNAMO/lib/router/kv-router.
# 2. Build and install into a venv:
uv venv --python 3.12 $DYNAMO/.venv
uv pip install --python $DYNAMO/.venv/bin/python maturin numpy matplotlib pyyaml  # plus Dynamo's Python deps
uv pip install --python $DYNAMO/.venv/bin/python -e $DYNAMO --no-deps
VIRTUAL_ENV=$DYNAMO/.venv CARGO_TARGET_DIR=$DYNAMO/target \
  $DYNAMO/.venv/bin/maturin develop --uv --release -m $DYNAMO/lib/bindings/python/Cargo.toml
```

Plugin unit tests: `cargo test --manifest-path router-plugin/Cargo.toml`.

Trace: Mooncake FAST'25 tool-agent trace, `FAST25-release/traces/toolagent_trace.jsonl` from <https://github.com/kvcache-ai/Mooncake>.

## Run

```bash
$DYNAMO/.venv/bin/python -m kvroute.cli pipeline \
  --trace toolagent_trace.jsonl --out results/run1 --speed 16
```

Results land in `results/run1/`: `REPORT.md`, `results.json`, `compare_*.png`, `training_curve.png`, `model.json` (the trained policy parameters, usable directly as the `parameters` of a `cs221-learned-cost` entry in a Dynamo `--router-policy-config` YAML).

Evaluate a frozen model on other trace windows, arrival rates, or traces:

```bash
$DYNAMO/.venv/bin/python -m kvroute.cli evaluate \
  --trace toolagent_trace.jsonl --model results/toolagent_20p10d/model.json \
  --out results/eval_toolagent_windows --starts 12000 14000 16000 18000 19608 --n 4000 --speeds 16 24 32
$DYNAMO/.venv/bin/python scripts/ablation_default_scale.py results/eval_toolagent_windows
```

Optimize for throughput instead of TTFT (closed-loop replay, steady-state tokens/s):

```bash
$DYNAMO/.venv/bin/python -m kvroute.search --trace synthetic_trace.jsonl \
  --out results/throughput_synthetic_v2 --train-concurrency 128 256 512 768 \
  --hidden 8 --scope all --iters 20 --pop 48 --sigma 0.3
```

All replays run with Dynamo's deterministic replay mode. Closed-loop throughput is steady-state: tokens of requests that finish while the full in-flight count is held, after a 20% warm-up; whole-run averages include the drain tail and understate throughput by about 30% on 4,000-request windows.

AgentX (Weka traces) in the offline replay: `kvroute.search --trace-format weka --trace <train sessions> --test-trace <test sessions> --kv-tokens 16000000 --train-concurrency <lanes>`; with `--trace-format weka`, the load values are lanes of concurrent sessions.

Live AgentX with the real client (AIPerf 0.14 `--scenario agentx`), against a live Dynamo frontend and mocker workers on one machine:

```bash
DYN_PY=$DYNAMO/.venv/bin/python AIPERF=<venv>/bin/aiperf TRACES=<dir of Weka session JSON files> \
OUT=results/live/learned_c512 POLICY=configs/live/learned_synthetic_20x10.yaml CONC=512 \
  scripts/live_agentx.sh
```

Leave `POLICY` empty for Dynamo's built-in selector. `P`, `D`, `KV_TOKENS`, `DURATION` (default 3600), `PORT` and `BOOT` (first bootstrap port) are configurable.

Routing as an MDP, with the four algorithms of the course's reinforcement-learning lecture (model-based value iteration, Monte Carlo, SARSA, Q-learning) learned offline from logged decisions; results and the four rounds in [results/mdp_worker/README.md](results/mdp_worker/README.md):

```bash
$DYNAMO/.venv/bin/python scripts/mdp_worker.py collect --seeds 0-95   # behavior logs, ~4 min on 12 cores
$DYNAMO/.venv/bin/python scripts/mdp_worker.py fit --seeds 0-95       # four Q tables -> plugin networks
$DYNAMO/.venv/bin/python scripts/mdp_worker.py evaluate --seeds 0-15  # 16 test seeds, ~6 min
```

Mooncake tool-agent comparison at a balanced topology (results and reading in [results/mooncake/README.md](results/mooncake/README.md)): pick the prefill/decode split, train the learned selector there (with and without the stronger router settings; `--router-kwargs` applies KvRouterConfig settings during collection and to the learned policies), then compare everything on the held-out windows:

```bash
$DYNAMO/.venv/bin/python scripts/mooncake_topology.py --trace toolagent --total 30   # split sweep on training windows
$DYNAMO/.venv/bin/python -m kvroute.cli pipeline --trace toolagent_trace.jsonl \
  --out results/mooncake/toolagent/18p12d/train --prefill 18 --decode 12 --speed 20 \
  --train-n 8000 --test-n 8000 --rounds 4 --eval-speeds 16 20 24 27
$DYNAMO/.venv/bin/python scripts/mooncake_screen.py --trace toolagent           # ~2 min
$DYNAMO/.venv/bin/python scripts/mdp_mooncake.py collect                        # the MDP study on Mooncake, then fit, evaluate
$DYNAMO/.venv/bin/python scripts/mdp_mooncake.py fit --variant cache            # the same with the cache lead in the state, then evaluate --variant cache
$DYNAMO/.venv/bin/python scripts/mdp_mooncake.py diagnose                       # where the MDP policies route, coupling and confounding checks
$DYNAMO/.venv/bin/python scripts/mooncake_miss_breakdown.py run   # 3C miss breakdown on Mooncake (60 replays), then report
$DYNAMO/.venv/bin/python scripts/demo.py --pause        # the video demo (~2.5 min; Enter between steps): pick the P/D split, train
                                                         # the MLP live at it and watch its decisions (prefill and decode workers),
                                                         # phantom load (counted vs left, per prefill worker), the MLP's gain against
                                                         # progress-aware load and the WSPT queue, AgentX and the two workloads side
                                                         # by side; each step also plays on its own:
                                                         # scripts/demo.py watch (or train, load, ...); --steps load,screen for a
                                                         # subset; keep the default 60 epochs when recording
```

Run from this directory with `PYTHONPATH=.`. Each replay process uses a few GB of memory; lower `--jobs` on small machines. The numbers from the 2026-11-20 runs are in [results/SUMMARY.md](results/SUMMARY.md).

## Limitations

- Mocker engines use Dynamo's default timing model, not a calibrated profile of a real GPU and model; absolute TTFT numbers are simulator numbers.
- The model sees only the chosen worker's outcome per request (bandit feedback); ε-exploration and the aggregation rounds reduce, but do not remove, that bias.
- Decision logging and exploration are for simulation only; serving should run with neither.
- Replays are deterministic for Dynamo's built-in router and, since 2026-12-05, for the `cs221-learned-cost` plugin. Before that, the plugin broke ties in the router's candidate order, which changes from process to process, so learned-policy numbers in `results/SUMMARY.md` vary by about ±2% between runs. Dynamo's `dynamo-two-tier-cost-fn` plugin (`two_tier`) still varies by about ±1%.

## AI-use disclosure for this code

AI coding assistance is allowed for Impact-track code. All files in this repository were generated by Claude Code (Claude Opus 5.5) at the author's direction (2026-11-20 to 2026-12-06) and reviewed by the author: `router-plugin/Cargo.toml`, `router-plugin/src/lib.rs`, `kvroute/__init__.py`, `kvroute/sim.py`, `kvroute/mlp.py`, `kvroute/cli.py`, `kvroute/report.py`, `kvroute/search.py`, `kvroute/explain.py`, `kvroute/decisions.py`, every file in `scripts/` (including `c256_screen.py`, `warmup_split.py`, `headroom.py`, `train_steady.py`, `live_agentx.sh`, `live_summary.py`, `live_study.py`, `mdp_worker.py`, `mdp_mooncake.py`, `mooncake_topology.py`, `mooncake_screen.py`, `mooncake_miss_breakdown.py`, `demo.py`), `configs/default_like_mlp.json`, `configs/default_equivalent_linear.json`, `configs/live/*.yaml`, `patches/*.patch` (changes to the Dynamo worktree: polynomial prefill-load estimator, EFT queue order), `figures/*.tex` and `figures/build.sh` (draft diagrams, not used in the final report), `results/SUMMARY.md`, `results/mdp_worker/README.md`, `results/mooncake/README.md` and `results/mdp_worker/global/mdp_worker_global.py`, `README.md`. The author chose the problem, the topology (20 prefill / 10 decode workers; for the Mooncake study, a balanced prefill/decode split, which the sweep put at 18 / 12), the focus on the Mooncake traces, the simulator, the decision to learn a TTFT cost model, and, for the MDP study, the per-worker formulation, the comparison of the four algorithms from the course's reinforcement-learning lecture, and adding the worker's cache information to the MDP state. Update this section as files become human-written or human-modified.
