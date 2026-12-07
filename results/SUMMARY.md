# Results summary (2026-11-20)

The project has two scenarios. The primary one is the Mooncake tool-agent trace at a balanced 18P/12D topology, in [mooncake/README.md](mooncake/README.md) (2026-12-05); it supersedes the 20P/10D Mooncake numbers in this file with deterministic learned-policy replays, the stronger router settings and the per-worker MDP. The second is AgentX agentic-coding sessions at 8P/6D: [c256/steady_screen/hiconc_l512_8p6d.md](c256/steady_screen/hiconc_l512_8p6d.md) (replay), [live_agentx/SUMMARY.md](live_agentx/SUMMARY.md) (live runs) and [mdp_worker/README.md](mdp_worker/README.md) (MDP study).

All numbers come from Dynamo offline replay (mocker engines, default timing model), with 20 prefill and 10 decode workers, on the Mooncake FAST'25 traces. Arrival rate is the trace's own rate multiplied by the speedup. Lower TTFT is better. Simulator numbers, not GPU numbers.

## 1. Training (`toolagent_20p10d/`)

Train on tool-agent requests 0–8,000 at 16x; 4 collection rounds (ε = 0.3, then 0.1); MLP 8→32→32→1 on log TTFT; 32,000 logged decisions in total.

| round | behavior policy | samples | val R² |
|---|---|---|---|
| 0 | additive heuristic + ε 0.3 | 8,000 | 0.83 |
| 1 | model r1 + ε 0.1 | 16,000 | 0.80 |
| 2 | model r2 + ε 0.1 | 24,000 | 0.79 |
| 3 | model r3 + ε 0.1 | 32,000 | 0.80 |

Rust plugin and numpy model agree to 4e-15 on 8,000 logged test decisions.

Permutation importance (largest first): queued prefill tokens, request length, hit ratio, relative prefill load, uncached tokens.

## 2. Held-out tool-agent windows (`eval_toolagent_windows/`)

Final model, frozen. Five 4,000-request windows from the later part of the trace (starts 12,000–19,608), never used for training. Mean TTFT change relative to Dynamo's default KV router, averaged over windows:

| arrival rate | learned | two_tier | least_loaded | windows where learned < kv_default |
|---|---|---|---|---|
| 16x | −0.3% | +26.6% | +52.4% | 2 of 5 (all within ±3%) |
| 24x | −8.8% | +22.2% | +103.2% | 5 of 5 |
| 32x | −23.0% | −18.1% | +47.3% | 5 of 5 |

## 3. Ablation: retune Dynamo's default instead (`eval_toolagent_windows/tune/`)

Same windows. Mean (p90) TTFT change relative to `kv_default`:

| arrival rate | learned | prefill_load_scale 0.5 | 2 | 4 | 8 |
|---|---|---|---|---|---|
| 16x | −0.4% (−1.3%) | +0.1% (+0.4%) | +0.4% (+0.7%) | +0.0% (+0.8%) | +0.1% (−0.3%) |
| 24x | −10.2% (−12.1%) | +0.6% (+1.1%) | +1.7% (+2.8%) | +0.6% (+1.1%) | +0.2% (+0.1%) |
| 32x | −23.3% (−6.8%) | +1.0% (−0.8%) | +0.8% (−1.5%) | +0.6% (−0.7%) | +0.3% (−2.5%) |

Retuning the single load weight moves TTFT by under 2%. Two runs of the same configuration (sections 2 and 3) differ by up to 1.5 points, which is the replay's run-to-run noise.

## 4. Different workload: conversation trace (`eval_conversation/`)

Model trained on tool-agent only. Four 4,000-request windows of the Mooncake conversation trace (longer prompts, mean 12k tokens). Mean TTFT change relative to `kv_default`:

| arrival rate | kv_default mean TTFT | learned | two_tier | least_loaded |
|---|---|---|---|---|
| 24x | 0.8–1.8 s | −9.9% | −2.2% | +26.3% |
| 32x | 4.5–7.6 s (overloaded) | −10.1% | −7.9% | +13.2% |
| 44x | 9.4–12.9 s (overloaded) | −19.1% | −3.2% | +6.5% |

## 5. Throughput

**Open loop** (sections 2–4): requests arrive at trace timestamps, so tokens/s follows the arrival rate. At 24x every policy, round robin included, lands at 810k–877k total tok/s; the spread is tail-drain noise.

**Closed loop** (`eval_toolagent_closedloop/`): replay keeps N requests in flight and ignores timestamps, so throughput is an outcome. Mean total tok/s change relative to `kv_default`, five windows:

| in flight | two_tier | least_loaded | round_robin | learned | learned, per window |
|---|---|---|---|---|---|
| 64 | −1.0% | −1.3% | −7.0% | −0.5% | |
| 128 | −0.0% | −0.2% | −4.4% | +0.3% | |
| 256 | −0.0% | −1.1% | −2.7% | −0.1% | −1.5% … +1.0% |
| 512 | −2.3% | −2.1% | −4.4% | +1.1% | −6.0% … +3.5% |
| 1024 | +2.8% | −0.6% | −2.0% | +1.5% | −0.7% … +3.8% |

The same closed-loop configuration run twice gave 671k and 636k tok/s, so closed-loop noise is about 5%: no throughput difference above noise.

**Capacity under a TTFT target** (`eval_toolagent_slo_sweep/`): highest arrival speedup (step 2x) whose p90 TTFT meets the target, averaged over five windows:

| p90 TTFT target | kv_default | two_tier | learned |
|---|---|---|---|
| 500 ms | 23.2x | 16.8x | 24.0x |
| 1 s | 25.6x | 25.2x | 25.6x |
| 2 s | 27.6x | 28.4x | 27.6x |

Mean p90 TTFT (ms) by speedup: every policy hits a cliff near 26–28x. The learned policy is lower just before it (24x: 405 vs 477) but does not move it.

| speedup | 16 | 20 | 24 | 26 | 28 | 32 | 36 |
|---|---|---|---|---|---|---|---|
| kv_default | 315 | 363 | 477 | 808 | 1552 | 3608 | 5405 |
| two_tier | 462 | 557 | 720 | 1088 | 1723 | 3335 | 4807 |
| learned | 312 | 342 | 405 | 754 | 1447 | 3452 | 4619 |

**Why routing barely moves throughput here.** Routing can only raise throughput by saving prefill compute through prefix reuse. On these windows the reuse a single infinite cache could reach is 0.50–0.52 (longest previously seen prefix, 512-token blocks). KV-aware policies already reach 0.44–0.50 (`kv_default` 0.44–0.48, `learned` 0.47–0.49, `two_tier` 0.49–0.50), so there is little prefill left to save. Doubling decode workers raised closed-loop throughput 21% and doubling prefill workers 11%, so prefill is only part of the bottleneck.

**Measurement fixes after section 5.** The closed-loop numbers above were taken before two fixes: (a) replay was not in deterministic mode, so the same configuration varied by about 5%; (b) throughput was averaged over the whole run including the drain tail, which understated it by about 30% on 4,000-request windows. From section 6 on, every replay runs in Dynamo's deterministic mode and closed-loop throughput is steady state (requests finishing while the full in-flight count is held, after 20% warm-up). Policies loaded through router-policy YAML (two_tier, least_loaded, tuned default, learned) still vary by 0.1–1% between repeats; Dynamo's built-in selector and round robin repeat exactly.

## 6. Which workload can a router speed up?

Steady-state tok/s, `kv_default`, 512 in flight, deterministic:

| trace (input / output tokens) | 20P/10D | 40P/10D (2x prefill) | 20P/20D (2x decode) |
|---|---|---|---|
| tool-agent (8.6k / 182) | 785k | 809k (+3%) | 1,162k (+48%) |
| synthetic (15.3k / 149) | 1,982k | 2,491k (+26%) | not monotone |

On the tool-agent trace the 20P/10D cluster is decode-bound: even doubling prefill capacity adds 3%, and every decode-pool policy (default, least-loaded, two-tier, round robin) lands within ±1% (785–813k). No prefill or decode routing policy can raise throughput much there. The synthetic trace is prefill-bound, and routing moves throughput a lot (round robin 1,072k, `kv_default` 1,982k, two_tier 2,209k), so it is where a throughput objective can be tested.

## 7. Learning for throughput (`throughput_synthetic_v2*/`)

Why the TTFT model is the wrong objective: it picks the worker that gives *this* request the lowest TTFT, which spreads shared prefixes across workers. On the synthetic trace, prefix reuse falls to 0.25–0.41 at high concurrency and throughput drops below `kv_default` (supervised_ttft row below).

Method (`kvroute/search.py`): train on synthetic requests 0–2,000, test on 2,000–3,993. Warm start: an 8→8→1 TTFT MLP fit on ε-greedy decisions logged in closed loop. Then cross-entropy-method policy search over all 81 weights; each candidate replays the training half at 128, 256, 512 and 768 in flight and is scored by mean steady tok/s relative to `kv_default`; 20 iterations × 48 candidates, about 3.5 minutes. Baseline tuning gets the same objective: a grid over Dynamo's default cost (`overlap_score_credit` 0.5–4 × `prefill_load_scale` 0.25–4) picks `overlap_score_credit 4, prefill_load_scale 1`.

Training objective (relative to `kv_default`): CEM 1.087 (seed 0) and 1.084 (seed 1); tuned default 1.035; two_tier 1.035.

Held-out steady tok/s (k), seed 0, mean of 4 repeats ± sd:

| in flight | kv_default | two_tier | tuned default | learned (CEM) | learned vs kv_default | learned vs best baseline |
|---|---|---|---|---|---|---|
| 128 | 1,910 | 1,906 ± 2 | 1,958 ± 7 | 1,964 ± 2 | +2.8% | +0.3% (tie) |
| 256 | 2,032 | 2,377 ± 9 | 2,329 ± 3 | 2,402 ± 7 | +18.2% | +1.1% |
| 384 | 1,743 | 2,196 ± 23 | 2,159 ± 15 | 2,336 ± 9 | +34.0% | +6.4% |
| 512 | 1,485 | 1,801 ± 17 | 1,695 ± 11 | 2,052 ± 10 | +38.2% | +13.9% |
| 768 | 1,239 | 1,294 ± 15 | 1,287 ± 4 | 1,536 ± 10 | +24.0% | +18.7% |

Seed 1 (single run each): learned +2.1%, +18.0%, +36.7%, +37.2%, +20.7% vs `kv_default`; vs best baseline −0.9%, +1.0%, +9.0%, +18.0%, +15.2%. Mean over loads: +23.7% (seed 0), +22.9% (seed 1); two_tier +12.4–13.8%, tuned default +11.2–12.4%.

The learned policy also has the lowest mean TTFT from 256 in flight up (896 / 1,942 / 3,358 / 7,109 ms vs two_tier 1,001 / 2,069 / 3,729 / 7,264) and the highest prefix reuse (0.66 / 0.62 / 0.57 / 0.46 vs two_tier 0.64 / 0.60 / 0.53 / 0.41; `kv_default` 0.51 / 0.48 / 0.42 / 0.33). It keeps more prefixes in cache as load rises instead of letting placement thrash them.

Other traces with the same frozen policy (`eval_cem_conversation/`, `eval_cem_toolagent/`; columns vs `kv_default`): both are decode-bound, so throughput does not move (−0.5% to +1.6%). TTFT: tool-agent −10.7% at 24x open loop, +3.0% / −1.6% at 256 / 512 in flight; conversation −2.0% at 24x, +6.7% / +8.5% at 256 / 512 in flight (two_tier: +14.7% / +5.2%).

## 8. What the throughput policy learned (`explain_cem/`, `explain_supervised/`)

`python -m kvroute.explain` on the held-out synthetic half, 20P/10D, 512 in flight, 1,993 decisions:

| | throughput policy (CEM) | supervised TTFT model | Dynamo default |
|---|---|---|---|
| picks the most-cached worker | 94% | 77% | 41% agreement with CEM |
| picks the least-queued worker | 27% | 41% | |
| 1k cached tokens is worth … queued prefill tokens (median, IQR) | 15.9k (11.5–29.5k) | 4.1k (−0.3–13.9k) | 1k by construction |
| one more active request is worth … queued prefill tokens | −1.1k (−1.4–2.2k), sign not consistent | −2.1k | 0 |

When the most-cached worker is not the least-loaded one (760 decisions), the CEM policy still picks the most-cached worker 90–98% of the time when it has up to 20k more queued tokens, and 74–83% of the time when it has 20k to over 80k more. It is a cache-sticky router with an escape valve at very large queue gaps. Queues on single workers reach 350k tokens at this load, so Dynamo's 1:1 trade routes mostly by load and gives up reuse (`cost_contour.png`).

Why this raises throughput when prefill is the bottleneck: prefill work per request is its uncached tokens, and when every worker has a queue, imbalance does not idle anyone, so minimizing total work wins. Keeping a prefix on one worker also avoids duplicating it across caches, so more distinct prefixes stay resident (reuse 0.46 vs 0.33 for `kv_default` at 768 in flight). At 128 in flight some workers idle, balance matters again, and the advantage shrinks to a tie. On decode-bound traces the extra queueing buys no throughput, which is why TTFT gets worse there (section 7). The active-request weight has no consistent sign, so CEM did not use that feature; it should not be read as a preference.

## 9. Other topologies (`topology_general/`)

Synthetic trace, held-out half. Load is set per prefill worker (6.4, 12.8, 25.6, 38.4 requests in flight per prefill worker, capped at 768) so every topology sees the same pressure. Two learned policies: `single_20x10` (section 7, trained only on 20P/10D, evaluated zero-shot) and `cem_throughput` (CEM trained on 10P/5D, 20P/10D, 20P/20D and 30P/10D at once, 15 conditions; training objective 1.073 vs tuned default 1.038, two_tier 1.030). The tuned default was re-tuned on the same multi-topology objective (`overlap_score_credit 4, prefill_load_scale 2`).

Mean steady tok/s change vs `kv_default`, averaged over loads:

| topology | in training | two_tier | tuned default | single_20x10 (zero-shot) | multi-topology CEM | best learned vs best baseline |
|---|---|---|---|---|---|---|
| 10P/5D | yes | +18.8% | +19.1% | +27.5% | +28.6% | +7.3% |
| 20P/10D | yes | +9.3% | +9.3% | +20.2% | +19.7% | +10.2% |
| 20P/20D | yes | +15.3% | +14.6% | +25.6% | +25.8% | +9.4% |
| 30P/10D | yes | +6.5% | +6.4% | +11.1% | +11.5% | +5.0% |
| 8P/4D | no | +16.9% | +15.6% | +25.9% | +27.8% | +7.2% |
| 10P/10D | no | +25.0% | +24.9% | +36.3% | +36.6% | +8.1% |
| 16P/8D | no | +12.1% | +12.7% | +23.2% | +23.3% | +9.3% |
| 24P/6D | no | +6.1% | +6.1% | +11.4% | +10.9% | +4.5% |
| 12P/12D | no | +17.6% | +18.3% | +34.3% | +36.0% | +14.6% |

Per condition (34 topology × load pairs), learned vs the best of `kv_default`, two_tier and tuned default: `single_20x10` median +2.7% (range −1.7% to +26.9%), multi-topology CEM median +1.6% (−1.7% to +32.9%). Every condition within ±1.7% of the best baseline is at the lowest one or two loads; at 25.6 and 38.4 per prefill worker the learned policies win.

Reading: the cache-sticky rule transfers across cluster size and prefill:decode ratio without retraining, because its features are per worker and the load was normalized per worker. Training on several topologies did not add much. Gains are largest where decode capacity is ample relative to prefill (10P/10D, 12P/12D: +36%) and smallest where decode is scarce (24P/6D, 30P/10D: +11%), matching section 6: a prefill router helps in proportion to how much prefill limits throughput.

## 10. AgentX (SemiAnalysis Weka trace)

Data: `semianalysisai/cc-traces-weka-062126` (public, Apache-2.0): 393 Claude Code sessions with sub-agents, 98,827 requests, mean input about 219k tokens and output about 1.1k. Sessions up to 3 MB (292) were split by alternation into 146 training and 146 held-out sessions (`data/agentx_weka/{train,test}_sessions.jsonl`, and one JSON file per session in `{train,test}_traces/` for AIPerf).

### Offline replay (Dynamo replay, AISimulate's AgentX profile)

Lanes = concurrent sessions; 600 s profile, 10 s global and 300 s tree idle caps, seeded snapshot start. 20P/10D, training sessions, steady tok/s:

| KV tokens per worker | lanes | kv_default | round_robin | two_tier | 40P/10D | 20P/20D |
|---|---|---|---|---|---|---|
| 1M (mocker default) | 512 | 323k, TTFT 61 s, reuse 0.35 | 311k | 314k | 321k | 376k |
| 4M | 1,024 | 797k, reuse 0.47 | 760k | 790k | 778k | 1,168k |
| 16M | 512 | 1,230k, TTFT 2.4 s, reuse 0.83 | 991k | 1,241k | | |
| 16M | 1,024 | 1,789k, reuse 0.76 | 1,098k | 1,815k | 2,078k | 2,109k |
| 16M | 2,048 | 1,852k, TTFT 52 s, reuse 0.52 | 992k | 2,193k | | |

At the mocker's default 1M tokens per worker, AgentX contexts (about 120k tokens) thrash the caches, decode KV memory binds, and no routing policy matters. 16M tokens per worker behaves like a real deployment and makes routing matter under load.

Zero-shot, held-out sessions, 16M KV tokens, steady tok/s vs `kv_default` (mean TTFT, prefix reuse):

| lanes | two_tier | tuned default (from synthetic) | learned, synthetic 20P/10D |
|---|---|---|---|
| 512 | +5.1% (2.4 s, 0.86) | +4.1% (2.3 s, 0.85) | +3.4% (2.4 s, 0.86) |
| 1,024 | −0.5% (8.5 s, 0.79) | +5.0% (6.5 s, 0.82) | +5.2% (6.6 s, 0.83) |
| 1,536 | +4.0% (23.0 s, 0.70) | +11.1% (14.8 s, 0.79) | +10.0% (14.9 s, 0.80) |
| 2,048 | +13.4% (39.3 s, 0.67) | +13.6% (38.0 s, 0.67) | +14.0% (33.9 s, 0.71) |

`kv_default` at those loads: 1,132k / 1,686k / 1,900k / 1,885k tok/s, mean TTFT 2.7 / 8.8 / 30.2 / 52.1 s. The synthetic-trained policy transfers to AgentX: clearly better than `kv_default` under cache pressure, on par with the tuned default and two_tier on throughput, lowest TTFT at 2,048 lanes. Fine-tuning on AgentX training sessions was started and then stopped in favor of the live AIPerf harness below; it has no result.

### Live harness: AIPerf 0.14 `--scenario agentx` against a live 20P/10D mocker deployment

`scripts/live_agentx.sh` starts the Dynamo frontend (KV router, optional `--router-policy-config`), 20 prefill and 10 decode live mocker workers (file-based discovery, 16M KV tokens each), and runs AIPerf 0.14.0 `--scenario agentx` on the held-out session files. The preset auto-sets first-turn cache-busting, the 10 s system idle cap and `ignore_eos`.

Local smoke tests at 4 concurrent sessions (`--unsafe-override` for the 120 s duration and the local trace directory; `submission_valid=false`):

| policy | requests | errors | mean TTFT | AIPerf theoretical prefix hit |
|---|---|---|---|---|
| Dynamo default | 83 | 0 | 129.3 ms | 96.4% |
| learned (`configs/live/learned_synthetic_20x10.yaml`) | 83 | 0 | 129.0 ms | 96.4% |

A third run with decision logging confirmed that the live frontend routes every prefill request through `cs221-learned-cost` (72 logged decisions, 20 candidate workers each). At 4 sessions the 30 workers are idle and every policy behaves the same; the comparison needs AgentX-scale concurrency (hundreds to thousands of sessions, 3,600 s runs).

## 11. More inputs, and throughput vs balance (`throughput_v3/`, `throughput_v4_w*/`)

**Live diagnosis that motivated it** (`live_agentx/STUDY.md`, `scripts/live_study.py`): in the live AgentX runs the learned policy's whole TTFT gap is engine-side (round trip 145 → 175 ms at 256 sessions, 152 → 182 ms at 512); tokenization (about 100–150 ms, p99 1.5–2.9 s) is the same for both policies. It loses almost no cached blocks (432 vs 22,273) but gains no hit rate (0.909 vs 0.905) because 16M tokens per worker is not scarce, and it runs prefill workers 9–10× imbalanced in active requests (Dynamo default: 2–2.6×). Live throughput is unchanged (−0.1% to −0.8%): AgentX sessions are think-time bound at these loads.

**New inputs** (plugin now has 13): mean queued prefill over candidates, share of idle workers, number of workers, active requests relative to the mean, request tokens over the worker's KV capacity. Resident-block occupancy is logged but not an input: Dynamo's offline replay does not supply resident-block counts, so a model trained there would see a constant. Older 8-input models still load (a model reads the first inputs it was trained on).

**Training**: synthetic trace, 20P/10D, 128–768 in flight, 1M and 16M KV tokens per worker; start from the section 7 policy padded with zero weights for the new inputs; CEM 20 × 48 over all 121 weights (13 → 8 → 1). Held-out half of the trace on 20P/10D, 10P/10D and 24P/6D, both KV sizes.

| policy | objective | steady tok/s vs `kv_default` (6 topology × KV cells) | p90 TTFT vs `kv_default` |
|---|---|---|---|
| two_tier | — | +5.7% to +19.2% | +1.3% to +7.4% |
| tuned default (re-tuned on the same objective) | — | +8.1% to +18.5% | −5.2% to −2.1% |
| previous (section 7) | throughput | +12.2% to +31.9% | +2.5% to +10.3% |
| throughput only, new inputs (v3) | throughput | +9.0% to +38.8% | +19.1% to +36.4% |
| **balanced, new inputs (v4, w = 0.1)** | throughput − 0.1 × p90 regression | **+8.7% to +21.5%** | **−5.6% to −0.7%** |
| balanced (v4, w = 0.3) | throughput − 0.3 × p90 regression | +9.0% to +21.0% | −6.3% to −1.8% |

Ranges are over the six cells of each search's own evaluation; the same policy evaluated in two searches differs by up to about 3 points (plugin policies are not bit-for-bit deterministic). The v4 policy beats two_tier on both throughput and p90 TTFT in all six cells, and beats the tuned default on throughput in all six (by 0.6–5 points) with p90 equal or better in five.

Reading: with a throughput-only reward the search uses the new inputs to be even more cache-sticky (v3): a few points of throughput for 20–36% worse p90 TTFT. Charging p90 regressions teaches balance. `kvroute.explain` at 20P/10D, 512 in flight:

| | previous (section 7) | balanced v4 |
|---|---|---|
| picks the most-cached worker | 94% | 97% |
| 1k cached tokens worth … queued prefill tokens (median) | 16.3k | 7.9k |
| one more active request costs … queued prefill tokens | −1.1k, sign not consistent | +3.9k, consistent (IQR 3.7–3.9k) |
| more queued prefill raises the cost | 81% of states | 100% of states |

The balanced policy still follows the cache when one worker clearly holds the prefix, but it now charges for request count and its cache-vs-queue trade is half as extreme. Whether it removes the live TTFT regression is checked in `live_agentx/balanced_c*`.

## 12. Router search loop (`results/loop/`)

**Calibrated AgentX simulator.** Dynamo replay with the AgentX profile, seeded snapshot start and `agentic_warmup` reproduces the live AIPerf runs: at 256 lanes, `kv_default` reaches 7.1 req/s and 153 ms mean / 303 ms p90 TTFT (live router-side: 7.6 req/s, 222 / 424 ms), and the learned policies' p50 TTFT change matches live (+6%). Without warmup, cold first requests inflate mean TTFT to 1.0 s. `scripts/agentx_check.py`.

**Rounds** (each scored on held-out data; selection score = throughput ratio − 0.1 × (p50 + p90 TTFT regressions) vs `kv_default`):

| round | what | outcome |
|---|---|---|
| 1 | synthetic, p90 vs p50+p90 penalty, start from v2 | ties the balanced v4 policy (within 0.7 points) |
| 2 | CEM trained on AgentX training sessions | 1.001 on training sessions, 0.965 held-out: does not generalize; AgentX throughput is ±0.4% for every policy |
| 3 | one policy trained on synthetic + AgentX at once (workloads weighted equally), from balanced v4 or from a Dynamo-equivalent network | training objective 1.019 / 1.027 vs 1.024 for a re-tuned Dynamo default: a tie |
| grid | Dynamo `dynamo-default-cost-fn`, `overlap_score_credit` 1–256 × `prefill_load_scale` 0.25–4, both workloads | best non-regressing configuration; plateau for credit 16–256 |

**Final leaderboard** (`loop/grid_both/GRID.md`, `loop/grid_edge/GRID.md`; synthetic held-out half on 20P/10D, 10P/10D, 24P/6D × 1M/16M KV at 128–768 in flight; AgentX held-out sessions at 256 / 512 / 1,024 lanes; changes vs `kv_default`):

| policy | overall score | synthetic tput / p50 / p90 | AgentX tput / p50 / p90 |
|---|---|---|---|
| learned, section 7 (`previous_v2`) | 1.094–1.098 | +23% / −39% / +4.5–4.9% | +0.2–0.5% / +4.4–4.7% / +28% |
| Dynamo default cost, credit 128 or 32, load scale 1 | 1.086 | +17% / −33% / −4.4% | +0–0.4% / −0.7 to −0.8% / −17.5 to −20% |
| Dynamo default cost, credit 16, load scale 4 | 1.083 | +17% / −32% / −4.9% | +0.2% / −1.0% / −19% |
| mixed-workload CEM (round 3) | 1.069 | +16% / −29% / −3.2% | +0.2% / +2.0% / +8.7% |
| balanced v4 (section 11) | 1.065 | +17% / −31% / −4.6% | +0.2% / +4.3% / +29% |
| two_tier | 1.038 | +14% / −27 to −28% / +2.5–3.3% | −0.1 to −0.2% / +6.1–6.5% / +51–56% |

**Final test on topologies never used for training or selection** (12P/12D and 16P/8D, both KV sizes, load per prefill worker; `loop/final_unseen/UNSEEN.md`): learned v2 +23% to +33% throughput, p90 −3.2% to +2.3%; Dynamo credit 32 +15% to +26%, p90 −3.8% to −7.8%; two_tier +14% to +21%, p90 −0.3% to +1.9%.

**Conclusion of the loop.**
- Best configuration with no regression on any metric or workload: Dynamo's own `dynamo-default-cost-fn` with a high prefix-overlap credit, `overlap_score_credit: 32, prefill_load_scale: 1` (`configs/live/dynamo_credit32.yaml`; any credit from 16 to 256 is within noise). It needs no plugin.
- Best for throughput alone on prefill-bound load: the learned section 7 policy, about 6 points more synthetic throughput than the best Dynamo configuration, at +28% AgentX p90 TTFT.
- Learning still found the direction: every learned policy pushed toward much stronger prefix affinity than Dynamo's default, and the best Dynamo setting is the one that encodes that affinity in Dynamo's own cost function.

**Live check (AIPerf 0.14 `--scenario agentx`, 20P/10D live mocker, held-out sessions, 600 s, one run each; `live_agentx/`):**

| sessions | policy | req/s | mean TTFT | p50 | p90 | p99 |
|---|---|---|---|---|---|---|
| 256 | Dynamo default | 7.61 | 280 ms | 163 | 486 | 2,048 |
| 256 | Dynamo credit 32 | 7.57 (−0.5%) | 294 (+5.0%) | 174 (+6.7%) | 545 (+12.1%) | 2,180 |
| 256 | learned v2 | 7.56 (−0.7%) | 307 (+9.6%) | 173 (+6.1%) | 550 (+13.2%) | 2,167 |
| 256 | balanced v4 | 7.60 (−0.1%) | 293 (+4.6%) | 172 (+5.5%) | 509 (+4.7%) | 2,099 |
| 512 | Dynamo default | 14.82 | 339 ms | 190 | 533 | 3,416 |
| 512 | Dynamo credit 32 | 14.77 (−0.3%) | 368 (+8.6%) | 207 (+8.9%) | 673 (+26.3%) | 3,336 |
| 512 | learned v2 | 14.78 (−0.3%) | 371 (+9.4%) | 203 (+6.8%) | 647 (+21.4%) | 3,631 |
| 512 | balanced v4 | 14.86 (+0.3%) | 366 (+8.0%) | 199 (+4.7%) | 645 (+21.0%) | 3,541 |

Live, every policy ties on throughput and every stickier configuration is 5–26% slower on TTFT than Dynamo's default. The calibrated simulator predicted the learned policies' direction at 512 sessions (+29% p90 predicted, +21% live) but not the credit-32 configuration's (−18% predicted, +26% live). Adding KV-event lag to the simulator (`scripts/lag_check.py`) moves the prediction toward live (−19.7% at 0 ms, −2.7% at 1 s lag) without reproducing it; the live path also has 100–150 ms of CPU-bound tokenization and contention on a shared machine that replay does not model.

**Final answer of the loop.**
- Agentic traffic like AgentX at the loads tested: keep Dynamo's default. Routing cannot change throughput there (session think time bounds it), and nothing beat the default on TTFT live.
- Prefill-bound, saturated traffic (synthetic trace, simulator only): the learned section 7 policy maximizes throughput (+23% to +33% vs default, including unseen topologies); Dynamo's default cost with `overlap_score_credit` 16–128 gives +15% to +26% with no p90 regression and needs no plugin. Neither is validated live, and the AgentX gap above is a warning: a live prefill-bound A/B is required before adopting either.

## Caveats

- Mocker timing is Dynamo's default model, not calibrated to a GPU and model.
- TTFT model: one training seed. Throughput search: two seeds, one held-out half of a 3,993-request trace (the synthetic trace is the only public Mooncake trace that is prefill-bound on 20P/10D), with load varied by in-flight count.
- The throughput result holds where prefill limits throughput. On decode-bound workloads no routing policy changes throughput, and the throughput-trained policy's TTFT ranges from −11% to +8.5% vs `kv_default`.
- At low load (16x and below) every KV-aware policy is about equal; gains appear only once prefill queues build.
- Throughput: see section 5. The mocker's default KV capacity may be large enough that placement rarely causes evictions; a smaller per-worker cache would give routing more reuse to win or lose.
- Whether `prefill_load_scale` acts on the prefill pool in disaggregated replay was not verified; it may be the wrong knob to tune.
