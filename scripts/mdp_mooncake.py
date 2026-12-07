"""The per-worker MDP study of scripts/mdp_worker.py on the Mooncake tool-agent trace, at the
balanced 18P/12D topology of results/mooncake/README.md.

The MDP, the four algorithms (model-based value iteration, Monte Carlo, SARSA, Q-learning) and the
compilation into the plugin come from mdp_worker.py. What changes:
- Data: the behavior policy (Dynamo's default cost with progress-aware load, epsilon-greedy)
  replays the training windows (requests 0-4,000 and 4,000-8,000) at the stable loads 16x-27x,
  with 24 exploration seeds each. Exploring is cheaper than on AgentX: a random worker recomputes
  a few thousand tokens, not 100k+, so epsilon is 0.1, as in the supervised pipeline.
- Buckets fit Mooncake requests: uncached tokens up to >= 64k, queued prefill up to >= 128k,
  requests in prefill up to >= 20.
- GAMMA is 0.995 per decision. Decisions come every ~7 ms at 20x (~0.1 s on AgentX), and a busy
  worker's backlog (p90 ~40k tokens, ~0.8 s of prefill) spans a few hundred decisions.
- Evaluation: the held-out windows and loads of mooncake_screen.py, scored the same way and
  reported next to the screen's policies.

`--variant cache` adds the worker's cache lead for the request to the state (the plugin feature
`cache_lead_k`: its cached prompt tokens minus the most any other worker holds), so that a worker
holding the request's prefix alone, one tied for it, and one behind are different states. Both
variants learn from the same logs.

`diagnose` (after both variants are evaluated) checks the behavior logs for cost that lands on other
workers and for confounding of the Monte Carlo estimates, compares value iteration's own routing
with the logged one in the same estimated model, and replays one held-out window with decision
logging to show where each policy sends requests.

    python scripts/mdp_mooncake.py collect                     # ~20 s on 12 cores
    python scripts/mdp_mooncake.py fit [--variant cache]       # ~6 min, ~12 min for the cache variant
    python scripts/mdp_mooncake.py evaluate [--variant cache]  # ~1 min, ~4 min for the cache variant
    python scripts/mdp_mooncake.py diagnose                    # ~6 min

Results: results/mooncake/toolagent/18p12d/mdp/{logs/, fit/, eval/, diagnose.md}; the cache
variant's fit/ and eval/ are in 18p12d/mdp_cache/.
"""

import argparse
import itertools
import json
import multiprocessing as mp
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml

from kvroute import sim

import mdp_worker as mw
import mooncake_screen as screen

PREFILL, DECODE = 18, 12
BASE = screen.ROOT / "results/mooncake/toolagent"
TRAIN_STARTS, TRAIN_N = (0, 4000), 4000
TRAIN_SPEEDS = (16.0, 20.0, 24.0, 27.0)
SEEDS = range(24)
EPISODES = list(itertools.product(TRAIN_STARTS, TRAIN_SPEEDS, SEEDS))  # episode id = position
TEST_STARTS = [12000, 14000, 16000, 18000, 19608]
TEST_SPEEDS = [16.0, 20.0, 24.0, 27.0, 30.0]
# Screen policies shown next to the MDP policies for reference.
SCREEN_POLICIES = ("progress_queue_wspt", "learned", "learned_in_system")

# diagnose: the window and load of the logged replays, the horizon of the coupling check in
# decisions, and the queued prefill (k tokens) from which a worker counts as busy.
DIAG_START, DIAG_SPEED, DIAG_H, BUSY_K = 16000, 20.0, 200, 32.0
# Local states (queued prefill bucket, requests-in-prefill bucket) of the confounding check.
DIAG_STATES = [(0, 0), (1, 1), (5, 3), (4, 6), (6, 1), (6, 4)]

CACHE_VARIANT = dict(
    OUT=BASE / "18p12d/mdp_cache", LOGS=BASE / "18p12d/mdp/logs", BUSY_C=3,
    C_EDGES=[-8.0, -2.0, -0.001, 0.001, 2.0, 8.0],
    C_NAMES=["behind >8k", "behind 2-8k", "behind <2k", "tied best", "lead <2k", "lead 2-8k", "lead >=8k"],
)

# At import, so that spawned workers see the same setting.
mw.configure(
    PREFILL=PREFILL, DECODE=DECODE, OUT=BASE / "18p12d/mdp",
    U_EDGES=[0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0],
    L_EDGES=[0.001, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0],
    N_EDGES=[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 13.0, 16.0, 20.0],
    GAMMA=0.995, EPSILON=0.1, STEADY_FROM_S=0, BUSY_L=(32.0, 64.0), BUSY_U=1,
    DATA_NOTE=(f"{len(EPISODES)} replays of the Mooncake tool-agent training windows (starts {list(TRAIN_STARTS)}, "
               f"{TRAIN_N} requests each) at {PREFILL}P/{DECODE}D, loads {[f'{v:g}x' for v in TRAIN_SPEEDS]}, "
               f"seeds {SEEDS.start}-{SEEDS.stop - 1}"),
)


def train_window(start: int):
    return BASE / "windows" / f"train_window_{start}.jsonl"


def collect(episode: int) -> str:
    start, speed, seed = EPISODES[episode]
    log = mw.LOGS / f"decisions_s{episode}.jsonl"
    if log.exists():
        log.unlink()  # the plugin appends
    out = sim.run(str(train_window(start)), mw.baseline_policy(log, seed), topology=sim.Topology(PREFILL, DECODE),
                  speed=speed, workdir=str(mw.WORK))
    slim = [{k: r[k] for k in mw.REQUEST_KEYS} for r in out["requests"]]
    (mw.LOGS / f"requests_s{episode}.json").write_text(json.dumps(slim))
    return str(log)


def evaluate(jobs: int, variant: str) -> None:
    fit_dir = mw.OUT / "fit"
    prefix = "mdp_cache_" if variant == "cache" else "mdp_"
    policies = [sim.BASELINES["kv_default"], sim.Policy("progress", router_kwargs=mw.PROGRESS), mw.baseline_policy()]
    policies += [mw.table_policy(f"{prefix}{alg}", yaml.safe_load((fit_dir / f"{alg}.yaml").read_text()))
                 for alg in mw.ALGORITHMS]
    work = [{"trace": str(BASE / "windows" / f"window_{s}.jsonl"), "policy": p, "speed": v, "start": s,
             "p": PREFILL, "d": DECODE, "workdir": "/tmp/kvroute_mooncake"}
            for p in policies for v in TEST_SPEEDS for s in TEST_STARTS]
    with ProcessPoolExecutor(jobs, mp_context=mp.get_context("spawn")) as pool:
        results = list(pool.map(screen.run_job, work))
    eval_dir = mw.OUT / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    (eval_dir / "results.json").write_text(json.dumps(results, indent=1))

    stored = {(r["policy"], r["speed"], r["window_start"]): r["metrics"]["mean_ttft_ms"]
              for r in json.loads((BASE / "18p12d/screen/results.json").read_text())}
    same = all(abs(stored[("kv_default", r["speed"], r["window_start"])] - r["metrics"]["mean_ttft_ms"]) < 1e-9
               for r in results if r["policy"] == "kv_default")
    reference = [r for r in json.loads((BASE / "18p12d/screen/results.json").read_text())
                 if r["policy"] in SCREEN_POLICIES]
    shown = list(SCREEN_POLICIES)
    if variant == "cache":
        # The same algorithms without the cache dimension, learned from the same logs.
        base = [r for r in json.loads((BASE / "18p12d/mdp/eval/results.json").read_text())
                if r["policy"].startswith("mdp_") and r["policy"].removeprefix("mdp_") in mw.ALGORITHMS]
        reference += base
        shown = [f"mdp_{alg}" for alg in mw.ALGORITHMS] + shown
    names = [p.name for p in policies] + shown
    stranded = [f"{r['policy']} {r['speed']:g}x window {r['window_start']}: {r['metrics']['done']} of 4000"
                for r in results if r["metrics"]["done"] < 4000]
    state = "queued prefill x requests in prefill" + (" x cache lead" if variant == "cache" else "")
    text = screen.report(results + reference, names, TEST_STARTS, TEST_SPEEDS,
                         f"Per-worker MDP policies (state: {state}) on the Mooncake tool-agent trace, "
                         f"{PREFILL}P/{DECODE}D, held-out windows")
    text += (f"\n`baseline` is Dynamo's default cost through the plugin with progress-aware load (the MDP policies' "
             f"behavior without exploration); the `mdp*` policies also use progress-aware load. The last "
             f"{len(shown)} rows are earlier results ({', '.join(shown)}); `kv_default` here matches the screen "
             f"exactly: {same}. Requests without a first token: {'; '.join(stranded) or 'none'}.\n")
    (eval_dir / "eval.md").write_text(text)
    print(text)


def behavior_checks(episodes: list) -> list[str]:
    """Two checks on the behavior logs (base state). Coupling: after an idle worker takes a request
    on a greedy decision, the requests it gets next and the holding of that worker and of the whole
    cluster over the next DIAG_H decisions, by the request's uncached tokens. Confounding: the Monte
    Carlo marginal cost Q(s, NONE) - Q(s, accept) of a request with < 1k uncached tokens, from all
    decisions (as fitted), from greedy ones, and from exploratory ones, where the worker was picked
    at random, so that an accept and a NONE share the same cluster context."""
    by_u = {}
    sids = [int(np.ravel_multi_index(ix, mw.STATE_SHAPE)) for ix in DIAG_STATES]
    returns = {(sid, kind, act): [] for sid in sids for kind in ("all", "greedy", "explore") for act in ("accept", "none")}
    for ep in episodes:
        hold = np.vstack([np.zeros((1, PREFILL)), np.cumsum(-ep.r, axis=0)])
        hits = np.vstack([np.zeros((1, PREFILL)), np.cumsum(np.eye(PREFILL)[ep.chosen], axis=0)])
        t = np.arange(len(ep.chosen) - DIAG_H)
        w = ep.chosen[t]
        keep = ~ep.explore[t] & (ep.s[t, w] == 0)  # state 0: no queued prefill, no request in prefill
        t, w = t[keep], w[keep]
        rows = np.stack([hits[t + 1 + DIAG_H, w] - hits[t + 1, w], hold[t + DIAG_H, w] - hold[t, w],
                         (hold[t + DIAG_H] - hold[t]).sum(axis=1)], axis=1)
        for u in np.unique(ep.u[t, w]):
            by_u.setdefault(int(u), []).append(rows[ep.u[t, w] == u])

        g, run = np.zeros_like(ep.r), np.zeros(PREFILL)
        for k in reversed(range(len(ep.r))):
            run = ep.r[k] + mw.GAMMA * run
            g[k] = run
        a = ep.actions()
        explore = np.broadcast_to(ep.explore[:, None], a.shape)
        for sid in sids:
            here = ep.s == sid
            for kind, mask in (("all", here), ("greedy", here & ~explore), ("explore", here & explore)):
                returns[(sid, kind, "accept")].append(g[mask & (a <= 1)])
                returns[(sid, kind, "none")].append(g[mask & (a == mw.NONE)])

    lines = [f"## Cost that lands on other workers (behavior logs, {len(episodes)} replays)", "",
             f"After an idle worker takes a request (greedy decisions): requests the same worker gets and holding "
             f"(seconds, undiscounted) over the next {DIAG_H} decisions.", "",
             "| uncached | decisions | requests to the same worker | that worker's holding | whole cluster's holding |",
             "|---|---|---|---|---|"]
    for u in sorted(by_u):
        x = np.concatenate(by_u[u])
        lines.append(f"| {mw.U_NAMES[u]} | {len(x)} | {x[:, 0].mean():.2f} | {x[:, 1].mean():.3f} | {x[:, 2].mean():.2f} |")
    lines += ["", "## Confounding of the Monte Carlo estimates", "",
              f"Marginal cost Q(s, NONE) - Q(s, accept) of a request with < 1k uncached tokens (discounted seconds of "
              f"holding, gamma {mw.GAMMA}), ± standard error, accepted requests in brackets.", "",
              "| worker state | all decisions (as fitted) | greedy decisions | exploratory decisions |", "|---|---|---|---|"]
    for sid in sids:
        cells = []
        for kind in ("all", "greedy", "explore"):
            ga = np.concatenate(returns[(sid, kind, "accept")])
            gn = np.concatenate(returns[(sid, kind, "none")])
            if len(ga) < mw.N_MIN or len(gn) < mw.N_MIN:
                cells.append(f"too few ({len(ga)})")
                continue
            se = np.sqrt(ga.var() / len(ga) + gn.var() / len(gn))
            cells.append(f"{gn.mean() - ga.mean():.3f} ± {se:.3f} ({len(ga)})")
        lines.append(f"| {mw.state_name(sid)} | " + " | ".join(cells) + " |")
    return lines


def vi_feedback(episodes: list) -> list[str]:
    """Value iteration's own routing against the logged routing, in the same estimated model. Runs
    the value iteration of mdp_worker.model_based_vi until its greedy routing repeats with period 2
    and stops before the repeat, so the table and the policy belong to one phase. Then compares, for
    workers with 32-64k queued prefill, how often each routing feeds them, their values, and the
    marginal cost of a request with < 0.5k uncached tokens."""
    n, r_hat, t_hat = mw.estimate_model(episodes)
    s_all, u_all = np.concatenate([ep.s for ep in episodes]), np.concatenate([ep.u for ep in episodes])
    tie_all, fallback = np.concatenate([ep.tie for ep in episodes]), np.concatenate([ep.chosen for ep in episodes])

    def sweep_once(q, pi):
        return r_hat + mw.GAMMA * t_hat @ np.append((pi * q).sum(1), 0.0)

    pi_log = n / np.maximum(n.sum(1, keepdims=True), 1)
    q_log = np.zeros_like(r_hat)
    for _ in range(8000):  # gamma^8000 < 1e-17
        q_log = sweep_once(q_log, pi_log)
    q, picks, pi, cycle = np.zeros_like(r_hat), [], None, None
    for sweep in range(20_000):
        if sweep % 10 == 0:
            new = mw.greedy_choice(q, n, s_all, u_all, tie_all, fallback)
            picks = (picks + [new])[-3:]
            if len(picks) == 3 and np.array_equal(picks[0], picks[2]) and not np.array_equal(picks[0], picks[1]):
                cycle = sweep
                break
            pi = mw.routing_policy(new, s_all, u_all)
        q = sweep_once(q, pi)
    v_log, v_vi = (pi_log * q_log).sum(1), (pi * q).sum(1)
    busy = [int(np.ravel_multi_index((6, i), mw.STATE_SHAPE)) for i in range(1, 9)]  # 32-64k queued, 1 to 10-12 requests
    one, two = busy[0], busy[1]
    lines = ["## Value iteration's own routing (state without the cache lead)", "",
             (f"The greedy routing repeats with period 2 from sweep {cycle}: {int((picks[0] != picks[1]).sum())} of "
              f"{len(s_all)} logged picks change at every recomputation. VI's routing below is the phase before the repeat."
              if cycle is not None else "The greedy routing did not repeat with period 2 within 20,000 sweeps."), "",
             f"A request with < 0.5k uncached tokens moves a worker in {mw.state_name(one)} to {mw.state_name(two)} "
             f"(probability {t_hat[one, 0, two]:.2f}); without it the worker stays in {mw.state_name(one)} "
             f"({t_hat[one, mw.NONE, one]:.2f}). Workers with 32-64k queued prefill, in the same estimated model, under the "
             "logged routing (the default cost with 10% exploration) and under VI's routing: share of worker-steps that "
             "accept a request, and V(s) (discounted seconds of holding, negative).", "",
             "| state | accepts: logged routing | accepts: VI's routing | V: logged routing | V: VI's routing |",
             "|---|---|---|---|---|"]
    for st in busy:
        lines.append(f"| {mw.state_name(st)} | {1 - pi_log[st, mw.NONE]:.3f} | {1 - pi[st, mw.NONE]:.3f} "
                     f"| {v_log[st]:.3f} | {v_vi[st]:.3f} |")
    lines += ["", "Marginal cost q(s, NONE) - q(s, accept) of a request with < 0.5k uncached tokens (discounted seconds):", "",
              "| state | logged routing | VI's routing |", "|---|---|---|"]
    for st in (busy[0], busy[3]):
        lines.append(f"| {mw.state_name(st)} | {q_log[st, mw.NONE] - q_log[st, 0]:+.3f} | {q[st, mw.NONE] - q[st, 0]:+.4f} |")
    return lines


def logged_replay(job: tuple) -> tuple[str, float]:
    name, params, log = job
    policy = sim.Policy(name, selection={"type": "cs221-learned-cost", "parameters": {**params, "log_path": log}},
                        router_kwargs=mw.PROGRESS)
    out = sim.run(str(BASE / "windows" / f"window_{DIAG_START}.jsonl"), policy, topology=sim.Topology(PREFILL, DECODE),
                  speed=DIAG_SPEED, workdir=str(mw.WORK))
    return name, float(np.mean([r["ttft_ms"] for r in out["requests"] if r["ttft_ms"] is not None]))


def where_routed(jobs: int) -> list[str]:
    """Replays one held-out window with decision logging and epsilon 0, so the decisions are those of
    the evaluation (checked through mean TTFT), and reports where each policy sends requests."""
    tables = {"baseline": mw.ts.default_equivalent()}
    stored = {}
    for variant, prefix in (("mdp", "mdp_"), ("mdp_cache", "mdp_cache_")):
        for alg in mw.ALGORITHMS:
            tables[prefix + alg] = yaml.safe_load((BASE / "18p12d" / variant / "fit" / f"{alg}.yaml").read_text())
        for r in json.loads((BASE / "18p12d" / variant / "eval" / "results.json").read_text()):
            if r["speed"] == DIAG_SPEED and r["window_start"] == DIAG_START:
                stored[r["policy"]] = r["metrics"]["mean_ttft_ms"]
    lines = [f"## Where the policies send requests ({DIAG_SPEED:g}x, held-out window {DIAG_START})", "",
             f"Busy: at least {BUSY_K:g}k tokens of queued prefill. Idle: no queued prefill and no request in prefill. "
             "A unique cache holder is a worker that holds more of the prompt than any other.", "",
             "| policy | mean TTFT (ms) | same as the evaluation | to a busy worker | to a busy worker while one was idle "
             "| unique cache holder exists | ... and the policy picked it | uncached tokens over the best candidate (k) |",
             "|---|---|---|---|---|---|---|---|"]
    with tempfile.TemporaryDirectory() as tmp:
        logs = {name: str(Path(tmp) / f"{name}.jsonl") for name in tables}
        with ProcessPoolExecutor(min(jobs, len(tables)), mp_context=mp.get_context("spawn")) as pool:
            mean_ttft = dict(pool.map(logged_replay, [(name, tables[name], logs[name]) for name in tables]))
        for name in tables:
            busy = busy_idle = unique = holder = 0
            extra = []
            with open(logs[name]) as f:
                for line in f:
                    d = json.loads(line)
                    x, c = np.asarray(d["features"], dtype=float), d["chosen"]
                    big = x[:, mw.F_L] >= BUSY_K
                    idle = (x[:, mw.F_L] < mw.L_EDGES[0]) & (x[:, mw.F_N] == 0)
                    busy += big[c]
                    busy_idle += big[c] and idle.any()
                    extra.append(x[c, mw.F_U] - x[:, mw.F_U].min())
                    if (x[:, mw.F_C] > 0).any():
                        unique += 1
                        holder += x[c, mw.F_C] > 0
            n = len(extra)
            lines.append(f"| {name} | {mean_ttft[name]:.1f} | {abs(mean_ttft[name] - stored[name]) < 1e-6} | {busy / n:.1%} "
                         f"| {busy_idle / n:.1%} | {unique / n:.1%} | {holder / max(unique, 1):.1%} | {np.mean(extra):.2f} |")
    return lines


def diagnose(jobs: int) -> None:
    episodes = mw.load_episodes(list(range(len(EPISODES))))
    lines = (["# Per-worker MDP on Mooncake: diagnostics", ""] + behavior_checks(episodes) + [""] + vi_feedback(episodes)
             + [""] + where_routed(jobs))
    text = "\n".join(lines) + "\n"
    (mw.OUT / "diagnose.md").write_text(text)
    print(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["collect", "fit", "evaluate", "diagnose"])
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--variant", choices=["base", "cache"], default="base")
    a = ap.parse_args()
    if a.variant == "cache" and a.command == "diagnose":
        ap.error("diagnose covers both variants; run it without --variant")
    if a.variant == "cache":
        mw.configure(**CACHE_VARIANT)
    if a.command == "collect":
        mw.LOGS.mkdir(parents=True, exist_ok=True)
        for start in TRAIN_STARTS:
            sim.slice_trace(screen.TRACES / "toolagent_trace.jsonl", train_window(start), start, TRAIN_N)
        with ProcessPoolExecutor(a.jobs, mp_context=mp.get_context("spawn")) as pool:
            for path in pool.map(collect, range(len(EPISODES))):
                print("wrote", path)
    elif a.command == "fit":
        mw.fit(list(range(len(EPISODES))))
    elif a.command == "evaluate":
        evaluate(a.jobs, a.variant)
    else:
        diagnose(a.jobs)


if __name__ == "__main__":
    main()
