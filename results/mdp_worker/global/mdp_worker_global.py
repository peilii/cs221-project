"""Prefill routing as an MDP, learned from simulator logs with the four RL algorithms of the
course's reinforcement-learning lecture: model-based value iteration, model-free Monte Carlo,
SARSA and Q-learning.

MDP. One step per prefill routing decision.
- State s: cluster pressure, the mean queued prefill over prefill workers (bucketed).
- Action a: the kind of worker picked, described by that worker's own state: the request's
  uncached tokens on it and its queued prefill (bucketed). Which actions exist at a step depends
  on the workers at that moment (a random set of available actions).
- Reward: minus the request's TTFT in seconds. Discount GAMMA per decision.

Data: the plugin's decision log under an epsilon-greedy behavior policy (Dynamo's default cost
with progress-aware load), on the training sessions; steady state only (arrivals 300 s or later).
All four algorithms learn offline from the same logged steps, in time order. Monte Carlo and SARSA
estimate the behavior policy's Q (on-policy); Q-learning and model-based value iteration estimate
the optimal Q (off-policy). Each greedy policy is compiled into the plugin's ReLU network (an exact
table lookup) and evaluated on the test sessions.

    python scripts/mdp_worker.py collect [--seeds 0-47] [--jobs 12]
    python scripts/mdp_worker.py fit
    python scripts/mdp_worker.py evaluate [--seeds 0-15] [--jobs 12]

Runs at 8P/6D with 512 AgentX sessions; evaluation uses the seeds of
results/c256/steady_screen/hiconc_l512_8p6d. Results: results/mdp_worker/.
"""

import argparse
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


# --- MDP abstraction --------------------------------------------------------------------------

# Bucket edges, in thousands of tokens; a bucket index counts the edges at or below the value.
# The pressure buckets reach 512k: with a top bucket at 64k (results/mdp_worker/v1_coarse), the
# state could not show that moving a request off its cached worker raises pressure further, and
# every learned policy recomputed its way into a self-sustaining overload (+270-320% mean TTFT).
U_EDGES = [1.0, 4.0, 16.0, 64.0]                        # request's uncached tokens on the worker
L_EDGES = [0.001, 8.0, 32.0, 128.0, 512.0]              # worker's queued prefill, progress-aware (< 1 token: idle)
P_EDGES = [0.001, 4.0, 16.0, 64.0, 128.0, 256.0, 512.0]  # mean queued prefill over prefill workers
F_U, F_L, F_P = (FEATURE_NAMES.index(n) for n in ("uncached_k", "prefill_load_k", "mean_prefill_load_k"))
NU, NL, NP = len(U_EDGES) + 1, len(L_EDGES) + 1, len(P_EDGES) + 1
NA = NU * NL
GAMMA = 0.9          # per decision; ~10 decisions is ~1 s at 10 req/s, the span of one long prefill
N_MIN = 20           # a policy only picks actions seen at least this often in that state
LR_FLOOR = 0.01      # SARSA / Q-learning step size: 1/n for the first 100 updates of (s, a), then 0.01
TIE = 1e-7           # within one table cell, prefer the lower default cost (uncached + queued prefill)
ALGORITHMS = ("model_based_vi", "monte_carlo", "sarsa", "q_learning")


def buckets(x, edges) -> np.ndarray:
    return (np.asarray(x, dtype=float)[..., None] >= np.asarray(edges)).sum(-1)


def actions_of(features: np.ndarray) -> np.ndarray:
    """Action index of every candidate row."""
    return buckets(features[:, F_U], U_EDGES) * NL + buckets(features[:, F_L], L_EDGES)


def state_of(features: np.ndarray) -> int:
    return int(buckets(features[0, F_P], P_EDGES))  # the same on every row


def action_name(a: int) -> str:
    def span(i, edges):
        lo = 0.0 if i == 0 else edges[i - 1]
        return f">={lo:g}" if i == len(edges) else f"{lo:g}-{edges[i]:g}"
    return f"u {span(a // NL, U_EDGES)}k, L {span(a % NL, L_EDGES)}k"


@dataclass
class Episode:
    """One replay's steady-state decisions, in time order."""
    s: np.ndarray       # state per step
    a: np.ndarray       # action taken
    r: np.ndarray       # reward: -TTFT, seconds
    mask: np.ndarray    # [step, action]: available at that step
    features: list      # per step, every candidate's features (for checks)
    chosen: np.ndarray  # chosen row
    explore: np.ndarray


def load_episodes(seeds: list[int]) -> list[Episode]:
    episodes = []
    for seed in seeds:
        req = {r["uuid"]: r for r in json.loads((LOGS / f"requests_s{seed}.json").read_text())}
        t0 = min(r["arrival_ms"] for r in req.values())
        rows = []
        with open(LOGS / f"decisions_s{seed}.jsonl") as f:
            for line in f:
                d = json.loads(line)
                r = req.get(d["rid"])
                if r is None or r["ttft_ms"] is None or r["arrival_ms"] - t0 < ts.STEADY_FROM_S * 1e3:
                    continue
                feats = np.asarray(d["features"], dtype=float)
                rows.append((feats, d["chosen"], -r["ttft_ms"] / 1e3, d["explore"]))
        avail = [actions_of(f) for f, *_ in rows]
        mask = np.zeros((len(rows), NA), dtype=bool)
        for t, acts in enumerate(avail):
            mask[t, acts] = True
        episodes.append(Episode(
            s=np.array([state_of(f) for f, *_ in rows]),
            a=np.array([acts[c] for acts, (_, c, _, _) in zip(avail, rows)]),
            r=np.array([r for _, _, r, _ in rows]),
            mask=mask,
            features=[f for f, *_ in rows],
            chosen=np.array([c for _, c, _, _ in rows]),
            explore=np.array([e for *_, e in rows], dtype=bool),
        ))
    return episodes


def visit_counts(episodes: list[Episode]) -> np.ndarray:
    n = np.zeros((NP, NA))
    for ep in episodes:
        np.add.at(n, (ep.s, ep.a), 1)
    return n


# --- The four algorithms ---------------------------------------------------------------------

def model_based_vi(episodes: list[Episode], gamma: float = GAMMA) -> np.ndarray:
    """Estimate the MDP from counts (transition probabilities, mean reward, and how often each set
    of actions is available in a state), then run value iteration on the estimated MDP."""
    n = visit_counts(episodes)
    reward = np.zeros((NP, NA))
    trans = np.zeros((NP, NA, NP + 1))  # last column: the episode ends
    masks = [[] for _ in range(NP)]
    for ep in episodes:
        np.add.at(reward, (ep.s, ep.a), ep.r)
        nxt = np.append(ep.s[1:], NP)
        np.add.at(trans, (ep.s, ep.a, nxt), 1)
        for s in range(NP):
            masks[s].append(ep.mask[ep.s == s])
    # Distinct available-action sets per state, with how often each occurred.
    sets = [np.unique(np.concatenate(m), axis=0, return_counts=True) for m in masks]
    seen = np.maximum(n, 1)
    r_hat, t_hat = reward / seen, trans / seen[..., None]
    pick = n >= N_MIN
    q = np.zeros((NP, NA))
    for _ in range(100_000):
        v = np.zeros(NP + 1)  # V(end) = 0
        for s in range(NP):
            # V(s) = E over available action sets in s of the best Q among actions the policy may pick.
            m, w = sets[s]
            best = np.where(m & pick[s], q[s], -np.inf).max(axis=1)
            fallback = np.where(m & (n[s] > 0), q[s], -np.inf).max(axis=1)
            best = np.where(np.isfinite(best), best, fallback)
            ok = np.isfinite(best)
            v[s] = np.average(best[ok], weights=w[ok]) if ok.any() else 0.0
        q_new = r_hat + gamma * t_hat @ v
        done = np.max(np.abs(q_new - q)[n > 0]) < 1e-10
        q = q_new
        if done:
            break
    q[n == 0] = np.nan
    return q


def monte_carlo(episodes: list[Episode], gamma: float = GAMMA) -> np.ndarray:
    """Q(s, a) = average discounted return after taking a in s (the behavior policy's Q)."""
    total, n = np.zeros((NP, NA)), np.zeros((NP, NA))
    for ep in episodes:
        g = 0.0
        for t in reversed(range(len(ep.r))):
            g = ep.r[t] + gamma * g
            total[ep.s[t], ep.a[t]] += g
            n[ep.s[t], ep.a[t]] += 1
    with np.errstate(invalid="ignore"):
        return np.where(n > 0, total / np.maximum(n, 1), np.nan)


def temporal_difference(episodes: list[Episode], gamma: float = GAMMA, off_policy: bool = False) -> np.ndarray:
    """SARSA (off_policy=False): bootstrap on the action the behavior took next. Q-learning: on the
    best next action that is available (among actions already updated, as the lecture's pi)."""
    q, n = np.zeros((NP, NA)), np.zeros((NP, NA))
    for ep in episodes:
        for t in range(len(ep.r)):
            s, a = ep.s[t], ep.a[t]
            nxt = 0.0
            if t + 1 < len(ep.r):
                s2 = ep.s[t + 1]
                if off_policy:
                    cand = ep.mask[t + 1] & (n[s2] > 0)
                    nxt = q[s2][cand].max() if cand.any() else 0.0
                else:
                    nxt = q[s2, ep.a[t + 1]]  # 0 until updated, as in the lecture
            n[s, a] += 1
            q[s, a] += max(1.0 / n[s, a], LR_FLOOR) * (ep.r[t] + gamma * nxt - q[s, a])
    q[n == 0] = np.nan
    return q


def learn(algorithm: str, episodes: list[Episode], gamma: float = GAMMA) -> np.ndarray:
    if algorithm == "model_based_vi":
        return model_based_vi(episodes, gamma)
    if algorithm == "monte_carlo":
        return monte_carlo(episodes, gamma)
    return temporal_difference(episodes, gamma, off_policy=algorithm == "q_learning")


# --- From a Q table to the router plugin --------------------------------------------------------

def table_cost(q: np.ndarray, n: np.ndarray) -> np.ndarray:
    """Per (state, action) cost for the router (lower is picked). Actions seen fewer than N_MIN
    times in a state get a cost above every known one, so they are picked only when nothing known
    is available (then the tie-break, the default cost, decides)."""
    known = (n >= N_MIN) & np.isfinite(q)
    cost = np.where(known, -q, 0.0)
    return np.where(known, cost, cost[known].max() + 1000.0)


def row_costs(cost: np.ndarray, features: np.ndarray) -> np.ndarray:
    """What the compiled plugin computes for every candidate row."""
    tie = TIE * (features[:, F_U] + features[:, F_L])
    return cost[state_of(features), actions_of(features)] + tie


def compile_table(cost: np.ndarray, steep: float = 1e4) -> dict:
    """The cost table as cs221-learned-cost parameters: a ReLU network that computes the table
    lookup exactly (outside 1/steep-wide bands below each edge, which logged values never hit).

    Layer 1: for every edge e of feature x, ReLU(steep (x - e) + 1) - ReLU(steep (x - e)) is a
    step, 0 below e and 1 at or above it; plus ReLU(x) for the two tie-break inputs. Layer 2: one
    unit per (state, action) cell, ReLU(sum of the three bucket indicators - 2), which is 1 in that
    cell and 0 elsewhere; plus the tie-break inputs passed through. Output: the cell's cost plus
    TIE x (uncached + queued prefill)."""
    feats = [(F_U, U_EDGES), (F_L, L_EDGES), (F_P, P_EDGES)]
    width_in = max(F_U, F_L, F_P) + 1
    w1, b1, step_unit = [], [], {}
    for k, (fi, edges) in enumerate(feats):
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

    def add_step(weights, k, j, coef):
        """Add coef x step_j of feature k (step = unit(+) - unit(-))."""
        weights[step_unit[(k, j, +1)]] += coef
        weights[step_unit[(k, j, -1)]] -= coef

    w2, b2, out = [], [], []
    for s in range(NP):
        for a in range(NA):
            cell = (a // NL, a % NL, s)  # bucket per feature, in feats order
            weights, bias = [0.0] * len(w1), -2.0
            for k, (_, edges) in enumerate(feats):
                i = cell[k]
                # Indicator of bucket i = step at edge i-1 (1 when i == 0) - step at edge i (0 past the last).
                if i == 0:
                    bias += 1.0
                else:
                    add_step(weights, k, i - 1, +1.0)
                if i < len(edges):
                    add_step(weights, k, i, -1.0)
            w2.append(weights)
            b2.append(bias)
            out.append(float(cost[s, a]))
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
    tables = {alg: learn(alg, episodes) for alg in ALGORITHMS}
    costs = {alg: table_cost(q, n) for alg, q in tables.items()}

    # Check the compiled network against the table on logged decisions, and compare decisions.
    sample = [(ep, t) for ep in episodes for t in range(0, len(ep.r), 7)]
    picks, max_err = {alg: [] for alg in ALGORITHMS}, 0.0
    for alg in ALGORITHMS:
        params = compile_table(costs[alg])
        (fit_dir / f"{alg}.yaml").write_text(yaml.safe_dump(params))
        for ep, t in sample:
            f = ep.features[t]
            want = row_costs(costs[alg], f)
            got = mlp.predict(params, f)
            max_err = max(max_err, float(np.max(np.abs(got - want))))
            picks[alg].append(int(np.argmin(want)))
    behavior = np.array([ep.chosen[t] for ep, t in sample])
    explored = np.array([ep.explore[t] for ep, t in sample])
    acts = [actions_of(ep.features[t]) for ep, t in sample]
    same_cell = lambda x, y: np.mean([ac[i] == ac[j] for ac, i, j in zip(acts, x, y)])

    lines = [
        "# Routing MDP: four RL algorithms on the same logged experience",
        "",
        f"Data: {len(seeds)} replays of the training sessions at {PREFILL}P/{DECODE}D, {LANES} sessions, behavior = "
        f"Dynamo default cost + progress-aware load with epsilon {EPSILON}; steady state only: {steps} steps "
        f"({np.mean(np.concatenate([ep.explore for ep in episodes])) * 100:.1f}% exploratory). "
        f"States {NP}, actions {NA}, gamma {GAMMA}, actions need >= {N_MIN} visits in a state to be picked. "
        f"Bucket edges (k tokens): uncached {U_EDGES}, worker queue {L_EDGES}, mean queue (state) {P_EDGES}.",
        "",
        f"Compiled plugin network vs table on {len(sample)} logged decisions: max |cost difference| {max_err:.2e}.",
        "",
        "## Visits per state",
        "",
        "| state (mean queued prefill) | steps | actions with >= N_MIN visits |",
        "|---|---|---|",
    ]
    for s in range(NP):
        lo = 0.0 if s == 0 else P_EDGES[s - 1]
        span = f">= {lo:g}k" if s == NP - 1 else f"{lo:g}-{P_EDGES[s]:g}k"
        lines.append(f"| {span} | {int(n[s].sum())} | {int((n[s] >= N_MIN).sum())} |")
    lines += ["", "## Decisions on logged steps (non-exploratory)", "",
              "Share of logged decisions where the policy picks a worker in a different table cell than the behavior did.", "",
              "| algorithm | differs from behavior |", "|---|---|"]
    keep = ~explored
    for alg in ALGORITHMS:
        p = np.array(picks[alg])
        lines.append(f"| {alg} | {(1 - same_cell(p[keep], behavior[keep])) * 100:.1f}% |")
    lines += ["", "Pairwise: share of decisions in a different cell.", "",
              "| | " + " | ".join(ALGORITHMS) + " |", "|---|" + "---|" * len(ALGORITHMS)]
    for x in ALGORITHMS:
        cells = [f"{(1 - same_cell(picks[x], picks[y])) * 100:.1f}%" for y in ALGORITHMS]
        lines.append(f"| {x} | " + " | ".join(cells) + " |")
    lines += ["", "## Q tables (seconds of discounted TTFT; higher is better), busiest common state first", ""]
    for s in sorted(range(NP), key=lambda s: -n[s].sum())[:3]:
        lines += [f"State {s} ({int(n[s].sum())} steps). Rows: actions with >= {N_MIN} visits.", "",
                  "| action | visits | " + " | ".join(ALGORITHMS) + " |", "|---|---|" + "---|" * len(ALGORITHMS)]
        for a in np.argsort(-n[s]):
            if n[s, a] < N_MIN:
                continue
            lines.append(f"| {action_name(a)} | {int(n[s, a])} | "
                         + " | ".join(f"{tables[alg][s, a]:.3f}" for alg in ALGORITHMS) + " |")
        lines.append("")
    (fit_dir / "fit.md").write_text("\n".join(lines) + "\n")
    np.savez(fit_dir / "tables.npz", n=n, **tables)
    print("\n".join(lines))


def evaluate_job(job):
    name, policy, seed = job
    return ss.evaluate((name, policy, seed, LANES, PREFILL, DECODE, None, False))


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
    rel, absl = ["mean", "p50", "p90", "p99", "req_s"], ["uncached_k", "regret_pct", "worker_cv"]
    base = {k: np.mean([by[("kv_default", s)][k] for s in seeds]) for k in rel}
    lines = [
        f"# Routing MDP policies: AgentX test sessions, {LANES} sessions, {PREFILL}P/{DECODE}D, seeds "
        f"{seeds[0]}-{seeds[-1]}",
        "",
        "TTFT and req/s: change vs the built-in KV router on the same seed, mean over seeds (min..max), and how "
        "many seeds improved. Other columns: absolute means. All learned policies use progress-aware load.",
        "",
        f"kv_default: TTFT mean {base['mean']:.1f} / p50 {base['p50']:.1f} / p90 {base['p90']:.1f} / p99 "
        f"{base['p99']:.0f} ms, {base['req_s']:.2f} req/s. Same per-seed means as the stored hiconc_l512_8p6d "
        f"screen: {same}.",
        "",
        "| policy | " + " | ".join(rel) + " | uncached k/req | regret % | worker CV |",
        "|---|" + "---|" * (len(rel) + len(absl)),
    ]
    for p in policies:
        cells = []
        for k in rel:
            ch = np.array([by[(p.name, s)][k] / by[("kv_default", s)][k] - 1 for s in seeds]) * 100
            better = np.sum(ch > 0) if k == "req_s" else np.sum(ch < 0)
            cells.append(f"{ch.mean():+.1f}% ({ch.min():+.1f}..{ch.max():+.1f}) {better}/{len(seeds)}")
        cells += [f"{np.mean([by[(p.name, s)][k] for s in seeds]):.2f}" for k in absl]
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
    ap.add_argument("--seeds", default=None, help="collect / fit: training seeds (0-47); evaluate: test seeds (0-15)")
    ap.add_argument("--jobs", type=int, default=12)
    a = ap.parse_args()
    if a.command == "collect":
        seeds = parse_seeds(a.seeds or "0-47")
        LOGS.mkdir(parents=True, exist_ok=True)
        with ProcessPoolExecutor(min(a.jobs, len(seeds)), mp_context=mp.get_context("spawn")) as pool:
            for path in pool.map(collect, seeds):
                print("wrote", path)
    elif a.command == "fit":
        fit(parse_seeds(a.seeds or "0-47"))
    else:
        evaluate(parse_seeds(a.seeds or "0-15"), a.jobs)


if __name__ == "__main__":
    main()
