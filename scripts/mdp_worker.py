"""Prefill routing as a per-worker MDP, learned from simulator logs with the four RL algorithms of
the course's reinforcement-learning lecture: model-based value iteration, model-free Monte Carlo,
SARSA and Q-learning.

Decomposition. The cluster's routing MDP (every worker's queue plus the request's cached prefix on
each worker) is too large for a table, so its Q-function is a sum of per-worker terms,
Q(x, a) = sum over prefill workers w of Q(s_w, a_w), with one table shared by all workers.

Per-worker MDP. One step per prefill routing decision (the cluster's clock).
- State s_w: the worker's queued prefill tokens (progress-aware) and its requests in prefill,
  bucketed.
- Action a_w: NONE when the request goes to another worker; otherwise the request's uncached
  tokens on this worker, bucketed.
- Reward r_w: minus the seconds that requests spend queued or in prefill on this worker until the
  next decision (a holding cost). Summed over workers and steps it is minus the total prefill-side
  TTFT. Discount GAMMA per decision.
A request goes to the worker with the lowest marginal cost Q(s_w, NONE) - Q(s_w, u_w): the extra
holding cost of taking it, its own wait plus the delay it adds for later requests on that worker.

Data: the plugin's decision log under an epsilon-greedy behavior policy (Dynamo's default cost with
progress-aware load) on the training sessions; steady state only (arrivals 300 s or later). All four
algorithms learn offline from the same logged steps, in time order. Monte Carlo and SARSA estimate
the behavior's Q (on-policy; routing on it is one step of policy improvement). Q-learning and
model-based value iteration estimate the optimal Q: the max at the next step is over the cluster's
routing choice, of which each worker's action is its share, with the other workers' states taken
from the logged steps. Each policy is compiled into the plugin's ReLU network (an exact table
lookup) and evaluated on the test sessions.

    python scripts/mdp_worker.py collect [--seeds 0-95] [--jobs 12]
    python scripts/mdp_worker.py fit [--seeds 0-95]
    python scripts/mdp_worker.py evaluate [--seeds 0-15] [--jobs 12]

Runs at 8P/6D with 512 AgentX sessions; evaluation uses the seeds of
results/c256/steady_screen/hiconc_l512_8p6d. Results: results/mdp_worker/ (its README lists the
earlier cluster-level MDP rounds). scripts/mdp_mooncake.py runs the same study on the Mooncake
tool-agent trace through configure().
"""

import argparse
import itertools
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from kvroute import FEATURE_NAMES, mlp, sim

import steady_screen as ss
import train_steady as ts

CODE = Path(__file__).resolve().parents[1]
OUT = CODE / "results" / "mdp_worker"
LOGS = OUT / "logs"
WORK = OUT / ".work"
PREFILL, DECODE, LANES = 8, 6, 512
PROGRESS = {"router_prefill_load_model": "ais"}
REQUEST_KEYS = ("uuid", "arrival_ms", "ttft_ms", "prefill_worker", "input_length", "reused_input_tokens",
                "prefill_admit_ms", "prefill_done_ms", "session")


# Exploration: a uniformly random prefill worker on this share of decisions. A random worker
# rarely holds the session's prefix, so each exploratory decision recomputes ~100k+ tokens; on
# training seed 0, steady mean TTFT is 0.32 s without exploration, 0.42 s at 0.01, 0.75 s at
# 0.02, 1.97 s at 0.05 and 43 s at 0.2 (collapse). Exploration stays at 0.01, with more seeds.
EPSILON = 0.01


def baseline_policy(log_path: Path | None = None, seed: int = 0) -> sim.Policy:
    """Dynamo's default prefill cost (uncached + queued prefill + KV footprint, 1:1:1) with
    progress-aware load, through the plugin so that its decisions can be logged. With a log path
    it explores: epsilon-greedy around the baseline, as the behavior policy for RL."""
    params = ts.default_equivalent()
    if log_path is not None:
        params = {**params, "log_path": str(log_path), "epsilon": EPSILON, "seed": 1000 + seed}
    name = "behavior" if log_path is not None else "baseline"
    return sim.Policy(name, selection={"type": "cs221-learned-cost", "parameters": params},
                      router_kwargs=PROGRESS)


def replay(trace: Path, policy: sim.Policy, seed: int) -> dict:
    return sim.run(str(trace), policy, topology=sim.Topology(PREFILL, DECODE, ts.KV), lanes=LANES,
                   trace_format="weka", agentic_profile=ts.PROFILE, agentic_warmup=True,
                   kv_event_lag_ms=ts.LAG_MS, snapshot_seed=seed, workdir=str(WORK))


def collect(seed: int) -> str:
    log = LOGS / f"decisions_s{seed}.jsonl"
    if log.exists():
        log.unlink()  # the plugin appends
    out = replay(ts.TRAIN, baseline_policy(log, seed), seed)
    slim = [{k: r[k] for k in REQUEST_KEYS} for r in out["requests"]]
    (LOGS / f"requests_s{seed}.json").write_text(json.dumps(slim))
    return str(log)


# --- Per-worker MDP ---------------------------------------------------------------------------

# Bucket edges; a bucket index counts the edges at or below the value. Tokens in thousands.
# Requests in prefill get fine buckets: under the default router a worker holding hot sessions'
# prefixes carries 5-54 requests, and with one ">= 5" bucket (results/mdp_worker/coarse_n) an
# extra request there left the state unchanged, so the bootstrapping methods (value iteration,
# SARSA, Q-learning) priced it at one step of holding and kept feeding that worker until most
# requests never finished.
U_EDGES = [1.0, 4.0, 16.0, 64.0, 128.0]                     # request's uncached tokens on the worker
L_EDGES = [0.001, 8.0, 32.0, 128.0, 256.0, 512.0, 1024.0]   # worker's queued prefill, progress-aware (< 1 token: idle)
N_EDGES = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 13.0, 16.0, 20.0, 25.0, 32.0, 40.0]  # worker's requests in prefill


def bucket_names(edges, unit="", idle=None):
    """Labels for the buckets of `edges`; without a unit the values are integer counts. With
    `idle`, the first bucket (below a tiny first edge) gets that name."""
    names = []
    for i in range(len(edges) + 1):
        lo = 0.0 if i == 0 else edges[i - 1]
        hi = edges[i] if i < len(edges) else None
        if hi is None:
            names.append(f">={lo:g}{unit}")
        elif not unit:
            names.append(f"{lo:g}" if hi - lo == 1 else f"{lo:g}-{hi - 1:g}")
        elif idle and i == 0:
            names.append(idle)
        elif i == 0 or (idle and i == 1):
            names.append(f"<{hi:g}{unit}")
        else:
            names.append(f"{lo:g}-{hi:g}{unit}")
    return names


U_NAMES = bucket_names(U_EDGES, "k")
L_NAMES = bucket_names(L_EDGES, "k", idle="idle")
N_NAMES = bucket_names(N_EDGES)
F_U, F_L, F_N, F_C = (FEATURE_NAMES.index(n) for n in ("uncached_k", "prefill_load_k", "active_requests",
                                                       "cache_lead_k"))
# Optional third state dimension, the worker's cache lead for the request (configure(C_EDGES=...)).
C_EDGES, C_NAMES = None, None
STATE_DIMS = ((F_L, L_EDGES), (F_N, N_EDGES))
DIMS = ((F_U, U_EDGES),) + STATE_DIMS
NU, NL, NN = (len(edges) + 1 for _, edges in DIMS)
STATE_SHAPE = (NL, NN)
NS = NL * NN          # local states
NONE = NU             # action: the request goes to another worker
NA = NU + 1
GAMMA = 0.98          # per decision (~0.1 s at 10 req/s); a long prefill holds requests for tens of decisions
N_MIN = 20            # a policy only routes to (state, uncached) cells seen at least this often
LR_FLOOR = 0.01       # SARSA / Q-learning step size: 1/n for the first 100 updates of a cell, then 0.01
TIE = 1e-7            # within one cell, prefer the lower default cost (uncached + queued prefill)
ALGORITHMS = ("model_based_vi", "monte_carlo", "sarsa", "q_learning")
STEADY_FROM_S = ts.STEADY_FROM_S    # decisions on requests arriving earlier (from the first arrival) are dropped
BUSY_L, BUSY_U = (128.0, 256.0), 1  # fit report: queued-prefill edges of the busy states, uncached bucket
BUSY_C = None                       # fit report: cache bucket of the busy states, with a cache dimension
DATA_NOTE = None                    # fit report: what the logs are; None describes the AgentX logs


def configure(**settings) -> None:
    """Run the study in another setting (scripts/mdp_mooncake.py). Accepts PREFILL, DECODE, OUT,
    LOGS (default OUT/logs), U_EDGES, L_EDGES, N_EDGES, C_EDGES and C_NAMES (a cache dimension of
    the state), GAMMA, EPSILON, STEADY_FROM_S, BUSY_L, BUSY_U, BUSY_C and DATA_NOTE, and recomputes
    the paths, bucket names and table sizes derived from them."""
    g = globals()
    for key, value in settings.items():
        if key not in ("PREFILL", "DECODE", "OUT", "LOGS", "U_EDGES", "L_EDGES", "N_EDGES", "C_EDGES", "C_NAMES",
                       "GAMMA", "EPSILON", "STEADY_FROM_S", "BUSY_L", "BUSY_U", "BUSY_C", "DATA_NOTE"):
            raise KeyError(key)
        g[key] = value
    g["LOGS"], g["WORK"] = settings.get("LOGS", OUT / "logs"), OUT / ".work"
    g["U_NAMES"], g["L_NAMES"], g["N_NAMES"] = (
        bucket_names(U_EDGES, "k"), bucket_names(L_EDGES, "k", idle="idle"), bucket_names(N_EDGES))
    g["STATE_DIMS"] = ((F_L, L_EDGES), (F_N, N_EDGES)) + (((F_C, C_EDGES),) if C_EDGES else ())
    g["DIMS"] = ((F_U, U_EDGES),) + STATE_DIMS
    g["NU"], g["NL"], g["NN"] = len(U_EDGES) + 1, len(L_EDGES) + 1, len(N_EDGES) + 1
    g["STATE_SHAPE"] = tuple(len(edges) + 1 for _, edges in STATE_DIMS)
    g["NS"], g["NONE"], g["NA"] = int(np.prod(STATE_SHAPE)), NU, NU + 1


def buckets(x, edges) -> np.ndarray:
    return (np.asarray(x, dtype=float)[..., None] >= np.asarray(edges)).sum(-1)


def local_state(features: np.ndarray) -> np.ndarray:
    return np.ravel_multi_index([buckets(features[..., fi], edges) for fi, edges in STATE_DIMS], STATE_SHAPE)


def request_bucket(features: np.ndarray) -> np.ndarray:
    return buckets(features[..., F_U], U_EDGES)


def state_name(s: int) -> str:
    idx = np.unravel_index(s, STATE_SHAPE)
    parts = [f"L {L_NAMES[idx[0]]}", f"n {N_NAMES[idx[1]]}"] + ([f"cache {C_NAMES[idx[2]]}"] if C_EDGES else [])
    return ", ".join(parts)


@dataclass
class Episode:
    """One replay's steady-state decisions in time order; column w is prefill worker w."""
    s: np.ndarray        # [T, W] each worker's local state before the decision
    u: np.ndarray        # [T, W] the request's uncached-token bucket on each worker
    tie: np.ndarray      # [T, W] uncached + queued prefill, k tokens (the plugin's tie-break)
    chosen: np.ndarray   # [T] worker the behavior picked
    r: np.ndarray        # [T, W] reward: minus holding seconds until the next decision
    explore: np.ndarray  # [T]
    sample: np.ndarray   # [T // 7, W, F] features of every 7th step, for checks

    def actions(self, chosen: np.ndarray | None = None) -> np.ndarray:
        """[T, W] each worker's action when `chosen` (default: the behavior's pick) gets the request."""
        chosen = self.chosen if chosen is None else chosen
        a = np.full(self.s.shape, NONE)
        rows = np.arange(len(a))
        a[rows, chosen] = self.u[rows, chosen]
        return a


def holding_seconds(arrive: np.ndarray, done: np.ndarray, tau: np.ndarray) -> np.ndarray:
    """Seconds that requests have spent in prefill on one worker from time 0 to each tau (times in
    ms): sum over requests of clip(tau - arrive, 0, done - arrive)."""
    a, b = np.sort(arrive), np.sort(done)
    ca, cb = np.concatenate([[0.0], np.cumsum(a)]), np.concatenate([[0.0], np.cumsum(b)])
    ka, kb = np.searchsorted(a, tau, side="right"), np.searchsorted(b, tau, side="right")
    return (tau * ka - ca[ka] - (tau * kb - cb[kb])) / 1e3


def load_episodes(seeds: list[int]) -> list[Episode]:
    episodes = []
    for seed in seeds:
        reqs = json.loads((LOGS / f"requests_s{seed}.json").read_text())
        by_id = {r["uuid"]: r for r in reqs}
        t0 = min(r["arrival_ms"] for r in reqs)
        times, feats, chosen, explore, mismatch = [], [], [], [], 0
        with open(LOGS / f"decisions_s{seed}.jsonl") as f:
            for line in f:
                d = json.loads(line)
                r = by_id.get(d["rid"])
                if r is None or r["arrival_ms"] - t0 < STEADY_FROM_S * 1e3:
                    continue
                assert sorted(d["workers"]) == list(range(PREFILL)), d["workers"]
                f_rows = np.asarray(d["features"], dtype=float)
                by_worker = np.empty_like(f_rows)
                by_worker[d["workers"]] = f_rows
                worker = d["workers"][d["chosen"]]
                mismatch += r["prefill_worker"] != worker
                times.append(r["arrival_ms"])
                feats.append(by_worker)
                chosen.append(worker)
                explore.append(d["explore"])
        assert mismatch == 0, f"seed {seed}: {mismatch} decisions disagree with the request's prefill worker"
        times, feats = np.array(times), np.stack(feats)
        assert np.all(np.diff(times) >= 0)
        # Holding cost per worker between consecutive decisions; the last step runs one mean gap.
        tau = np.append(times, times[-1] + (times[-1] - times[0]) / max(len(times) - 1, 1))
        r = np.zeros((len(times), PREFILL))
        for w in range(PREFILL):
            mine = [q for q in reqs if q["prefill_worker"] == w]
            arrive = np.array([q["arrival_ms"] for q in mine])
            done = np.array([np.inf if q["prefill_done_ms"] is None else q["prefill_done_ms"] for q in mine])
            r[:, w] = -np.diff(holding_seconds(arrive, done, tau))
        episodes.append(Episode(s=local_state(feats), u=request_bucket(feats), tie=feats[..., F_U] + feats[..., F_L],
                                chosen=np.array(chosen), r=r, explore=np.array(explore, dtype=bool),
                                sample=feats[::7]))
    return episodes


def counts(s: np.ndarray, a: np.ndarray) -> np.ndarray:
    return np.bincount((s * NA + a).ravel(), minlength=NS * NA).reshape(NS, NA).astype(float)


def visit_counts(episodes: list[Episode]) -> np.ndarray:
    return sum(counts(ep.s, ep.actions()) for ep in episodes)


def greedy_choice(q: np.ndarray, n: np.ndarray, s: np.ndarray, u: np.ndarray, tie: np.ndarray,
                  fallback: np.ndarray) -> np.ndarray:
    """The worker that greedy routing on table q picks at each step ([T, W] inputs): the highest
    marginal value Q(s, u) - Q(s, NONE) among workers whose two cells have >= N_MIN visits, else
    among visited ones, else the fallback; ties go to the lower default cost, as in the plugin."""
    with np.errstate(invalid="ignore"):
        value = q[s, u] - q[s, NONE] - TIE * tie
    pick, open_ = fallback.copy(), np.ones(len(s), dtype=bool)
    for least in (N_MIN, 1):
        ok = (n[s, u] >= least) & (n[s, NONE] >= least)
        has = ok.any(axis=1) & open_
        pick[has] = np.where(ok, value, -np.inf).argmax(axis=1)[has]
        open_ &= ~has
    return pick


# --- The four algorithms ---------------------------------------------------------------------

def estimate_model(episodes: list[Episode]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The per-worker MDP estimated from counts: visits n[s, a], mean reward r[s, a] and transition
    probabilities t[s, a, s'] (last column of s': the episode ends)."""
    n = visit_counts(episodes)
    reward, trans = np.zeros((NS, NA)), np.zeros((NS, NA, NS + 1))
    for ep in episodes:
        a = ep.actions()
        np.add.at(reward, (ep.s, a), ep.r)
        nxt = np.vstack([ep.s[1:], np.full((1, PREFILL), NS)])
        trans += np.bincount(((ep.s * NA + a) * (NS + 1) + nxt).ravel(),
                             minlength=NS * NA * (NS + 1)).reshape(NS, NA, NS + 1)
    seen = np.maximum(n, 1)
    return n, reward / seen, trans / seen[..., None]


def routing_policy(pick: np.ndarray, s_all: np.ndarray, u_all: np.ndarray) -> np.ndarray:
    """[state, action] the per-worker policy of a routing on the logged steps ([T] picks, [T, W]
    states and uncached buckets): the share of worker-steps in each state with each action."""
    a = np.full(s_all.shape, NONE)
    rows = np.arange(len(pick))
    a[rows, pick] = u_all[rows, pick]
    pi = counts(s_all, a)
    return pi / np.maximum(pi.sum(1, keepdims=True), 1)


def model_based_vi(episodes: list[Episode], gamma: float, max_sweeps: int = 20_000,
                   on_sweep=None) -> tuple[np.ndarray, str]:
    """Estimate the per-worker MDP from counts (transition probabilities, mean reward), then run
    value iteration. The max is over the cluster's routing choice: V(s) averages, over logged steps
    with a worker in s, the Q of that worker's share of the greedy routing, recomputed every 10
    sweeps. `on_sweep(sweep, delta, q, n)`, if given, is called after every sweep (progress display)."""
    n, r_hat, t_hat = estimate_model(episodes)
    s_all, u_all = np.concatenate([ep.s for ep in episodes]), np.concatenate([ep.u for ep in episodes])
    tie_all, fallback = np.concatenate([ep.tie for ep in episodes]), np.concatenate([ep.chosen for ep in episodes])
    q, pick, changed, delta = np.zeros((NS, NA)), None, True, np.inf
    for sweep in range(max_sweeps):
        if sweep % 10 == 0:
            new = greedy_choice(q, n, s_all, u_all, tie_all, fallback)
            changed = pick is None or not np.array_equal(new, pick)
            pick = new
            pi = routing_policy(pick, s_all, u_all)
        v = np.append((pi * q).sum(1), 0.0)  # V(end) = 0
        q_new = r_hat + gamma * t_hat @ v
        delta = np.max(np.abs(q_new - q)[n > 0])
        q = q_new
        if on_sweep is not None:
            on_sweep(sweep + 1, delta, q, n)
        if delta < 1e-10 and not changed and sweep % 10 == 9:
            break
    q[n == 0] = np.nan
    return q, f"{sweep + 1} sweeps, last change {delta:.1e}, greedy routing {'still changing' if changed else 'stable'}"


def monte_carlo(episodes: list[Episode], gamma: float, on_episode=None) -> np.ndarray:
    """Q(s, a) = average discounted return after a worker takes a in s (the behavior's Q).
    `on_episode(i, total, n)`, if given, is called after every episode (progress display)."""
    total, n = np.zeros((NS, NA)), np.zeros((NS, NA))
    for i, ep in enumerate(episodes):
        g, acc = np.zeros_like(ep.r), np.zeros(PREFILL)
        for t in reversed(range(len(ep.r))):
            acc = ep.r[t] + gamma * acc
            g[t] = acc
        a = ep.actions()
        np.add.at(total, (ep.s, a), g)
        n += counts(ep.s, a)
        if on_episode is not None:
            on_episode(i + 1, total, n)
    with np.errstate(invalid="ignore"):
        return np.where(n > 0, total / np.maximum(n, 1), np.nan)


def temporal_difference(episodes: list[Episode], gamma: float, off_policy: bool = False,
                        on_progress=None, every: int = 250) -> np.ndarray:
    """SARSA (off_policy=False): each worker bootstraps on the action it took next. Q-learning: on
    its share of the greedy routing at the next step (the max over the cluster's actions), with the
    current table. Q starts at 0, as in the lecture. `on_progress(decisions, mean_abs_td_error, q, n)`,
    if given, is called every `every` decisions (progress display)."""
    q, n = np.zeros((NS, NA)), np.zeros((NS, NA))
    done, td_sum, td_n = 0, 0.0, 0
    for ep in episodes:
        a = ep.actions()
        steps = len(ep.r)
        for t in range(steps):
            nxt = np.zeros(PREFILL)
            if t + 1 < steps:
                s2 = ep.s[t + 1]
                if off_policy:
                    j = greedy_choice(q, n, s2[None], ep.u[t + 1][None], ep.tie[t + 1][None], ep.chosen[t + 1:t + 2])[0]
                    a2 = np.full(PREFILL, NONE)
                    a2[j] = ep.u[t + 1, j]
                else:
                    a2 = a[t + 1]
                nxt = q[s2, a2]
            for w in range(PREFILL):
                s, act = ep.s[t, w], a[t, w]
                n[s, act] += 1
                td = ep.r[t, w] + gamma * nxt[w] - q[s, act]
                q[s, act] += max(1.0 / n[s, act], LR_FLOOR) * td
                td_sum, td_n = td_sum + abs(td), td_n + 1
            done += 1
            if on_progress is not None and done % every == 0:
                on_progress(done, td_sum / td_n, q, n)
                td_sum, td_n = 0.0, 0
    q[n == 0] = np.nan
    return q


def learn(algorithm: str, episodes: list[Episode]) -> tuple[np.ndarray, str]:
    # GAMMA is read here, at call time: configure() may have changed it after import.
    if algorithm == "model_based_vi":
        return model_based_vi(episodes, GAMMA)
    if algorithm == "monte_carlo":
        return monte_carlo(episodes, GAMMA), ""
    return temporal_difference(episodes, GAMMA, off_policy=algorithm == "q_learning"), ""


# --- From a Q table to the router plugin --------------------------------------------------------

def table_cost(q: np.ndarray, n: np.ndarray) -> np.ndarray:
    """[state, uncached bucket] marginal cost of routing the request to a worker (lower is picked):
    Q(s, NONE) - Q(s, u), discounted seconds of holding. Cells where either term has fewer than
    N_MIN visits cost more than every known cell, so they are picked only when no candidate is
    known (then the tie-break, the default cost, decides)."""
    with np.errstate(invalid="ignore"):
        cost = q[:, [NONE]] - q[:, :NU]
    known = (n[:, :NU] >= N_MIN) & (n[:, [NONE]] >= N_MIN) & np.isfinite(cost)
    return np.where(known, cost, cost[known].max() + 1000.0)


def row_costs(cost: np.ndarray, features: np.ndarray) -> np.ndarray:
    """What the compiled plugin computes for every candidate row."""
    return cost[local_state(features), request_bucket(features)] + TIE * (features[..., F_U] + features[..., F_L])


def compile_table(cost: np.ndarray, steep: float = 1e4) -> dict:
    """The cost table as cs221-learned-cost parameters: a ReLU network that computes the table
    lookup exactly (outside 1/steep-wide bands below each edge, which logged values never hit:
    tokens are whole and request counts are integers).

    Layer 1: for every edge e of feature x, ReLU(steep (x - e) + 1) - ReLU(steep (x - e)) is a
    step, 0 below e and 1 at or above it; plus ReLU(x) for the two tie-break inputs. Layer 2: one
    unit per cell of the uncached bucket and the state's buckets, ReLU(sum of the k bucket
    indicators - (k - 1)), which is 1 in that cell and 0 elsewhere; plus the tie-break inputs
    passed through. Output: the
    cell's cost plus TIE x (uncached + queued prefill)."""
    width_in = max(fi for fi, _ in DIMS) + 1
    w1, b1, step_unit = [], [], {}
    for k, (fi, edges) in enumerate(DIMS):
        for j, e in enumerate(edges):
            for sign, bias in ((+1, -steep * e + 1.0), (-1, -steep * e)):
                row = [0.0] * width_in
                row[fi] = steep
                step_unit[(k, j, sign)] = len(w1)
                w1.append(row)
                b1.append(bias)
    ident = {}
    for fi in (F_U, F_L):
        row = [0.0] * width_in
        row[fi] = 1.0
        ident[fi] = len(w1)
        w1.append(row)
        b1.append(0.0)

    w2, b2, out = [], [], []
    for cell in itertools.product(*(range(len(edges) + 1) for _, edges in DIMS)):
        weights, bias = [0.0] * len(w1), 1.0 - len(DIMS)
        for k, (_, edges) in enumerate(DIMS):
            # Indicator of bucket i = step at edge i-1 (1 when i == 0) - step at edge i (0 past the last).
            for j, coef in ((cell[k] - 1, +1.0), (cell[k], -1.0)):
                if j < 0:
                    bias += coef
                elif j < len(edges):
                    weights[step_unit[(k, j, +1)]] += coef
                    weights[step_unit[(k, j, -1)]] -= coef
        iu, *state_idx = cell
        w2.append(weights)
        b2.append(bias)
        out.append(float(cost[np.ravel_multi_index(state_idx, STATE_SHAPE), iu]))
    for fi in (F_U, F_L):
        weights = [0.0] * len(w1)
        weights[ident[fi]] = 1.0
        w2.append(weights)
        b2.append(0.0)
        out.append(TIE)
    return {
        "feature_mean": [0.0] * width_in,
        "feature_std": [1.0] * width_in,
        "layers": [{"weight": w1, "bias": b1}, {"weight": w2, "bias": b2}, {"weight": [out], "bias": [0.0]}],
    }


def table_policy(name: str, params: dict) -> sim.Policy:
    return sim.Policy(name, selection={"type": "cs221-learned-cost", "parameters": params}, router_kwargs=PROGRESS)


# --- Commands ---------------------------------------------------------------------------------

def fit(seeds: list[int]) -> None:
    episodes = load_episodes(seeds)
    n = visit_counts(episodes)
    steps = sum(len(ep.r) for ep in episodes)
    fit_dir = OUT / "fit"
    fit_dir.mkdir(parents=True, exist_ok=True)
    tables, notes = {}, {}
    for alg in ALGORITHMS:
        tables[alg], notes[alg] = learn(alg, episodes)
    costs = {alg: table_cost(q, n) for alg, q in tables.items()}

    # The compiled network must reproduce the table on logged candidates.
    max_err = 0.0
    for alg in ALGORITHMS:
        params = compile_table(costs[alg])
        (fit_dir / f"{alg}.yaml").write_text(yaml.safe_dump(params))
        for ep in episodes[:8]:
            for f in ep.sample:
                max_err = max(max_err, float(np.max(np.abs(mlp.predict(params, f) - row_costs(costs[alg], f)))))

    # Each policy's pick on every logged step, as the plugin would make it (exact ties aside).
    picks = {alg: np.concatenate([np.argmin(costs[alg][ep.s, ep.u] + TIE * ep.tie, axis=1) for ep in episodes])
             for alg in ALGORITHMS}
    s_all, u_all = np.concatenate([ep.s for ep in episodes]), np.concatenate([ep.u for ep in episodes])
    behavior = np.concatenate([ep.chosen for ep in episodes])
    explored = np.concatenate([ep.explore for ep in episodes])
    rows = np.arange(len(behavior))

    def cell(pick):
        return s_all[rows, pick] * NU + u_all[rows, pick]

    accepts = sum(counts(ep.s, ep.actions())[:, :NU] for ep in episodes)
    data = DATA_NOTE or f"{len(seeds)} replays of the training sessions at {PREFILL}P/{DECODE}D, {LANES} sessions"
    lines = [
        "# Routing as a per-worker MDP: four RL algorithms on the same logged experience",
        "",
        f"Data: {data}, behavior = Dynamo default cost + progress-aware load with epsilon {EPSILON}; "
        f"{'steady state only: ' if STEADY_FROM_S else ''}{steps} decisions x "
        f"{PREFILL} workers ({explored.mean() * 100:.1f}% exploratory). Local states {NS} (queued prefill x requests "
        f"in prefill{' x cache lead' if C_EDGES else ''}), actions {NA} (uncached bucket of an accepted request, or "
        f"NONE), gamma {GAMMA} per decision. Routing only uses (state, uncached) cells with >= {N_MIN} visits. Bucket "
        f"edges: uncached {U_EDGES}k, queued prefill {L_EDGES}k, requests {N_EDGES}"
        f"{f', cache lead {C_EDGES}k' if C_EDGES else ''}.",
        "",
        f"Compiled plugin network vs table on {sum(len(ep.sample) for ep in episodes[:8]) * PREFILL} logged "
        f"candidates: max |cost difference| {max_err:.2e}.",
        f"Model-based value iteration: {notes['model_based_vi']}.",
        "",
        f"## Visits per local state (the 30 busiest of {int((n.sum(1) > 0).sum())} visited)",
        "",
        "| state | worker-decisions | accepted | accepted by uncached bucket (" + ", ".join(U_NAMES) + ") |",
        "|---|---|---|---|",
    ]
    for s in np.argsort(-n.sum(1))[:30]:
        lines.append(f"| {state_name(s)} | {int(n[s].sum())} | {int(accepts[s].sum())} | "
                     + " / ".join(str(int(x)) for x in accepts[s]) + " |")
    keep = ~explored
    lines += ["", "## Decisions on logged steps (non-exploratory)", "",
              "Share of logged decisions where the policy sends the request to a worker in a different (state, "
              "uncached) cell than the behavior did.", "", "| algorithm | differs from behavior |", "|---|---|"]
    for alg in ALGORITHMS:
        lines.append(f"| {alg} | {np.mean(cell(picks[alg])[keep] != cell(behavior)[keep]) * 100:.1f}% |")
    lines += ["", "Pairwise: share of decisions in a different cell.", "",
              "| | " + " | ".join(ALGORITHMS) + " |", "|---|" + "---|" * len(ALGORITHMS)]
    for x in ALGORITHMS:
        lines.append(f"| {x} | " + " | ".join(f"{np.mean(cell(picks[x]) != cell(picks[y])) * 100:.1f}%"
                                               for y in ALGORITHMS) + " |")
    lines += ["", "## Marginal cost of routing a request to a worker (discounted seconds of holding; lower is "
              "picked)", "", "Cells with the most accepted requests.", "",
              "| worker state | uncached | accepted | " + " | ".join(ALGORITHMS) + " |",
              "|---|---|---|" + "---|" * len(ALGORITHMS)]
    for idx in np.argsort(-accepts.ravel())[:24]:
        s, u = divmod(int(idx), NU)
        if accepts[s, u] < N_MIN:
            break
        lines.append(f"| {state_name(s)} | {U_NAMES[u]} | {int(accepts[s, u])} | "
                     + " | ".join(f"{costs[alg][s, u]:.3f}" for alg in ALGORITHMS) + " |")
    u = BUSY_U  # a request whose prefix the worker holds
    busy = [L_EDGES.index(e) + 1 for e in BUSY_L]
    lines += ["", "## Does the cost of a busy worker rise with its queue?", "",
              f"Marginal cost of a request with {U_NAMES[u]} uncached tokens on a worker with "
              f"{' or '.join(L_NAMES[il] for il in busy)} queued prefill"
              f"{f' and cache {C_NAMES[BUSY_C]}' if C_EDGES else ''}, "
              f"by requests in prefill (cells with >= {N_MIN} accepted requests).", "",
              "| queued prefill | requests | accepted | " + " | ".join(ALGORITHMS) + " |",
              "|---|---|---|" + "---|" * len(ALGORITHMS)]
    for il in busy:
        for i_n in range(NN):
            s = int(np.ravel_multi_index((il, i_n) + ((BUSY_C,) if C_EDGES else ()), STATE_SHAPE))
            if accepts[s, u] >= N_MIN:
                lines.append(f"| {L_NAMES[il]} | {N_NAMES[i_n]} | {int(accepts[s, u])} | "
                             + " | ".join(f"{costs[alg][s, u]:.3f}" for alg in ALGORITHMS) + " |")
    if C_EDGES:
        lines += ["", "## Does the cost prefer the worker that holds the prefix?", "",
                  "Marginal cost of an accepted request on an idle worker, by the worker's cache lead for it (at the "
                  "uncached bucket with the most accepted requests in that state).", "",
                  "| cache lead | uncached | accepted | " + " | ".join(ALGORITHMS) + " |",
                  "|---|---|---|" + "---|" * len(ALGORITHMS)]
        for ic in range(len(C_EDGES) + 1):
            s = int(np.ravel_multi_index((0, 0, ic), STATE_SHAPE))
            ub = int(np.argmax(accepts[s]))
            if accepts[s, ub] >= N_MIN:
                lines.append(f"| {C_NAMES[ic]} | {U_NAMES[ub]} | {int(accepts[s, ub])} | "
                             + " | ".join(f"{costs[alg][s, ub]:.3f}" for alg in ALGORITHMS) + " |")
    (fit_dir / "fit.md").write_text("\n".join(lines) + "\n")
    np.savez(fit_dir / "tables.npz", n=n, **tables)
    print("\n".join(lines))


def evaluate_job(job):
    """One policy on one test seed, scored as steady_screen.evaluate does (TTFT over steady-state
    requests that got a first token), plus done_pct, the share of steady-state arrivals that got
    one, and mean_lb, the mean TTFT with the others counted as waiting until the run ended (a
    lower bound). A policy that strands requests on an overloaded worker looks fast on TTFT alone."""
    name, policy, seed = job
    out = sim.run(str(ts.TEST), policy, topology=sim.Topology(PREFILL, DECODE, ts.KV), lanes=LANES,
                  trace_format="weka", agentic_profile=ts.PROFILE, agentic_warmup=True,
                  kv_event_lag_ms=ts.LAG_MS, snapshot_seed=seed, workdir="/tmp/kvroute_steady_screen")
    reqs = out["requests"]
    t0 = min(r["arrival_ms"] for r in reqs)
    end = max(r[k] or 0.0 for r in reqs for k in ("arrival_ms", "prefill_done_ms", "first_token_ms"))
    arrived = [r for r in reqs if r["arrival_ms"] - t0 >= ts.STEADY_FROM_S * 1e3]
    finished = [r["ttft_ms"] is not None and r["prefill_done_ms"] is not None for r in arrived]
    done = [r for r, f in zip(arrived, finished) if f]
    ttft = np.array([r["ttft_ms"] for r in done], dtype=float)
    uncached = np.array([r["input_length"] - r["reused_input_tokens"] for r in done], dtype=float)
    regret = np.array([r["regret_tokens"] or 0 for r in done], dtype=float)
    per_worker = np.bincount([r["prefill_worker"] for r in done], weights=uncached, minlength=PREFILL)
    stat = lambda f: float(f(ttft)) if len(ttft) else float("nan")
    return name, seed, {
        "n": len(done), "mean": stat(np.mean), "p50": stat(lambda x: np.percentile(x, 50)),
        "p90": stat(lambda x: np.percentile(x, 90)), "p99": stat(lambda x: np.percentile(x, 99)),
        "req_s": out["metrics"]["req_s"], "uncached_k": stat(lambda _: uncached.mean() / 1e3),
        "regret_pct": regret.sum() / max(uncached.sum(), 1) * 100,
        "worker_cv": float(per_worker.std() / per_worker.mean()) if per_worker.sum() else float("nan"),
        "done_pct": float(np.mean(finished) * 100),
        "mean_lb": float(np.mean([r["ttft_ms"] if f else end - r["arrival_ms"] for r, f in zip(arrived, finished)])),
    }


def evaluate(seeds: list[int], jobs: int) -> None:
    fit_dir = OUT / "fit"
    policies = [sim.BASELINES["kv_default"], sim.Policy("progress", router_kwargs=PROGRESS), baseline_policy()]
    policies += [table_policy(alg, yaml.safe_load((fit_dir / f"{alg}.yaml").read_text())) for alg in ALGORITHMS]
    work = [(p.name, p, s) for p in policies for s in seeds]
    with ProcessPoolExecutor(jobs, mp_context=mp.get_context("spawn")) as pool:
        res = list(pool.map(evaluate_job, work))
    by = {(name, seed): m for name, seed, m in res}
    eval_dir = OUT / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    (eval_dir / "eval.json").write_text(json.dumps({f"{n}|{s}": m for (n, s), m in by.items()}, indent=1))

    stored = json.loads((ss.OUT / "hiconc_l512_8p6d.json").read_text())
    same = all(abs(stored[f"kv_default|{s}"]["mean"] - by[("kv_default", s)]["mean"]) < 1e-6
               for s in seeds if f"kv_default|{s}" in stored)
    rel = ["mean_lb", "mean", "p50", "p90", "p99", "req_s"]
    absl = ["done_pct", "uncached_k", "regret_pct", "worker_cv"]
    base = {k: np.mean([by[("kv_default", s)][k] for s in seeds]) for k in rel + ["done_pct"]}
    lines = [
        f"# Per-worker MDP policies: AgentX test sessions, {LANES} sessions, {PREFILL}P/{DECODE}D, seeds "
        f"{seeds[0]}-{seeds[-1]}",
        "",
        "TTFT and req/s: change vs the built-in KV router on the same seed, mean over seeds (min..max), and how "
        "many seeds improved. mean_lb counts steady-state requests that never got a first token as waiting until "
        "the run ended; the other TTFT columns cover finished requests only. done % = steady-state arrivals that "
        "finished. Other columns: absolute means. All learned policies use progress-aware load.",
        "",
        f"kv_default: TTFT mean {base['mean']:.1f} (with unfinished {base['mean_lb']:.1f}) / p50 {base['p50']:.1f} / "
        f"p90 {base['p90']:.1f} / p99 {base['p99']:.0f} ms, {base['req_s']:.2f} req/s, {base['done_pct']:.2f}% "
        f"finished. Same per-seed means as the stored hiconc_l512_8p6d screen: {same}.",
        "",
        "| policy | " + " | ".join(rel) + " | done % | uncached k/req | regret % | worker CV |",
        "|---|" + "---|" * (len(rel) + len(absl)),
    ]
    for p in policies:
        cells = []
        for k in rel:
            ch = np.array([by[(p.name, s)][k] / by[("kv_default", s)][k] - 1 for s in seeds]) * 100
            ok = np.isfinite(ch)
            if not ok.any():
                cells.append("no request finished")
                continue
            better = np.sum(ch[ok] > 0) if k == "req_s" else np.sum(ch[ok] < 0)
            note = f", {np.sum(~ok)} seeds none finished" if not ok.all() else ""
            cells.append(f"{ch[ok].mean():+.1f}% ({ch[ok].min():+.1f}..{ch[ok].max():+.1f}) {better}/{len(seeds)}{note}")
        cells += [f"{np.nanmean([by[(p.name, s)][k] for s in seeds]):.2f}" for k in absl]
        lines.append(f"| {p.name} | " + " | ".join(cells) + " |")
    (eval_dir / "eval.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def parse_seeds(text: str) -> list[int]:
    if "-" in text:
        lo, hi = map(int, text.split("-"))
        return list(range(lo, hi + 1))
    return [int(s) for s in text.split(",")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["collect", "fit", "evaluate"])
    ap.add_argument("--seeds", default=None, help="collect / fit: training seeds (0-95); evaluate: test seeds (0-15)")
    ap.add_argument("--jobs", type=int, default=12)
    a = ap.parse_args()
    if a.command == "collect":
        seeds = parse_seeds(a.seeds or "0-95")
        LOGS.mkdir(parents=True, exist_ok=True)
        with ProcessPoolExecutor(min(a.jobs, len(seeds)), mp_context=mp.get_context("spawn")) as pool:
            for path in pool.map(collect, seeds):
                print("wrote", path)
    elif a.command == "fit":
        fit(parse_seeds(a.seeds or "0-95"))
    else:
        evaluate(parse_seeds(a.seeds or "0-15"), a.jobs)


if __name__ == "__main__":
    main()
