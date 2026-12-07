"""Terminal demo of the project for the video, on the public Mooncake tool-agent trace.

Everything is computed during the demo (Dynamo offline replay, mocker engines, no GPU). Every replay
reports mean TTFT, the prefix hit rate and the cached prefix given up: prompt tokens cached on
another worker than the one chosen, as a share of the tokens prefilled.

  split    pick the prefill/decode split of 30 workers: the topology the routers are trained and
           screened on, and its capacity (the highest stable load)
  train    train the MLP router live: 4 DAgger rounds; loss per epoch; after each round, replay a
           validation window (requests 8,000-12,000): prefix hit rate, TTFT
  watch    the routers' decisions, request by request: every prefill worker's queued prefill,
           requests, cached prefix and cost, the pick, the cached prefix it gives up; default vs
           the MLP
  load     phantom load: what the default router counts as each prefill worker's load (an in-flight
           prefill in full until it ends) against the prefill actually left, moment by moment
  screen   the study's MLP against the default router, then the load fix and the WSPT queue, with
           and without the MLP (five held-out windows); the same numbers as the report
  agentx   the second scenario, AgentX agentic-coding sessions (public Weka traces): default vs
           the better setting, then the two workloads side by side: why routing helps each one
           differently

    python scripts/demo.py                       # all steps, ~2.5 minutes
    python scripts/demo.py --pause               # for recording: Enter between steps (keep the 60 epochs:
                                                 # a shorter-trained MLP can lose to the default in `watch`)
    python scripts/demo.py watch                 # one step on its own; any subset, e.g. `load screen`

Every step also runs on its own. Without the steps before it, a step uses what they would give: the
study's split (18P/12D, capacity 27x); for `watch`, the MLP trained by the last `train` run, else the study's;
for `agentx`, the Mooncake side of the comparison replays the two settings it needs. The MLP retrained
inside progress-aware load and the WSPT queue is always the study's model (train_in_system).
"""

import argparse
import json
import multiprocessing as mp
import os
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("DYN_LOG", "error")
os.environ.setdefault("RUST_LOG", "error")

import numpy as np
import plotext as plt
from rich import box
from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.spinner import Spinner
from rich.table import Table
from rich.text import Text

from kvroute import FEATURE_NAMES, mlp, sim

import miss_breakdown as mbx
import mooncake_miss_breakdown as mmb
import train_steady as ts
from mooncake_topology import STABLE_GROWTH

ROOT = Path(__file__).resolve().parents[1]
TRACE = Path.home() / "workspace/mooncake/main/FAST25-release/traces/toolagent_trace.jsonl"
TRAIN_TRACE = ROOT / "results/mooncake/toolagent/18p12d/train/train_trace.jsonl"
WINDOWS = ROOT / "results/mooncake/toolagent/windows"
WORK = Path("/tmp/kvroute_demo")
MODEL = WORK / "mlp.json"
STUDY_MODEL = ROOT / "results/mooncake/toolagent/18p12d/train/model.json"
# The same pipeline, collecting inside progress-aware load and the WSPT router queue.
SYSTEM_MODEL = ROOT / "results/mooncake/toolagent/18p12d/train_in_system/model.json"
VAL = WORK / "val_window.jsonl"
TOTAL = 30
P, D = 18, 12  # the split step sets these (main process only; jobs get the prefill count)
TRAIN_SPEED = 20
F = {n: i for i, n in enumerate(FEATURE_NAMES)}
STEPS = ["split", "train", "watch", "load", "screen", "agentx"]
console = Console(highlight=False)


# --- Replay jobs (top level, so that worker processes can run them) ---------------------------

def reuse(reqs: list[dict]) -> dict:
    """Prefix hit rate, and the cached prefix given up (cached on another worker than the chosen one)
    as a share of the tokens prefilled."""
    prefilled = sum(r["input_length"] - r["reused_input_tokens"] for r in reqs)
    return {"hit": sum(r["reused_input_tokens"] for r in reqs) / sum(r["input_length"] for r in reqs),
            "given_up": sum(r["regret_tokens"] or 0 for r in reqs) / max(prefilled, 1)}


def summarize(out: dict) -> dict:
    """Mean TTFT, prefix hit rate and cached prefix given up of one replay."""
    return {"ttft": out["metrics"]["mean_ttft_ms"], "metrics": out["metrics"], **reuse(out["requests"])}


def val_job(job):
    name, params, trace, speed, p = job
    policy = sim.BASELINES["kv_default"] if params is None else sim.learned(name, params)
    out = sim.run(trace, policy, topology=sim.Topology(p, TOTAL - p), speed=speed, workdir=WORK / f"val_{name}")
    return summarize(out)


def watch_job(job):
    name, params, router_kwargs, trace, speed, p = job
    log = WORK / f"watch_{name}.jsonl"
    out = sim.run_logged(Path(trace), params, log, router_kwargs=router_kwargs, name=name,
                         topology=sim.Topology(p, TOTAL - p), speed=speed, workdir=WORK / f"watch_{name}")
    keep = ("uuid", "arrival_ms", "decode_worker", "decode_admit_ms", "first_token_ms", "done_ms", "input_length",
            "output_length")
    return {**summarize(out), "log": str(log), "requests": [{k: r[k] for k in keep} for r in out["requests"]]}


def split_job(job):
    p, rate, trace = job
    out = sim.run(str(trace), sim.BASELINES["kv_default"], topology=sim.Topology(p, TOTAL - p), speed=rate,
                  workdir=WORK / f"split_{p}_{rate}_{Path(trace).stem}")
    reqs = sorted((r for r in out["requests"] if r["ttft_ms"] is not None), key=lambda r: r["arrival_ms"])
    fifths = np.array_split([r["ttft_ms"] for r in reqs], 5)
    pre = [r["prefill_done_ms"] - r["arrival_ms"] for r in reqs if r["prefill_done_ms"] is not None]
    dec = [r["first_token_ms"] - r["prefill_done_ms"] for r in reqs
           if r["prefill_done_ms"] is not None and r["first_token_ms"] is not None]
    return {"p": p, "rate": rate, "growth": float(np.mean(fifths[-1]) / np.mean(fifths[0])),
            "complete": len(reqs) == len(out["requests"]), "pre": float(np.mean(pre)), "dec": float(np.mean(dec))}


def load_job(job):
    """One default-router replay of the validation window, with each request's prefill timeline."""
    trace, speed, p = job
    out = sim.run(trace, sim.BASELINES["kv_default"], topology=sim.Topology(p, TOTAL - p), speed=speed,
                  workdir=WORK / f"load_{speed}")
    keep = ("prefill_worker", "arrival_ms", "queue_wait_ms", "prefill_admit_ms", "prefill_done_ms", "input_length",
            "reused_input_tokens")
    return [{k: r[k] for k in keep} for r in out["requests"]]


def screen_job(job):
    name, policy, load, start, p = job
    out = sim.run(str(mmb.window(start)), policy, topology=sim.Topology(p, TOTAL - p), speed=load,
                  workdir=WORK / f"screen_{name}_{load}_{start}")
    return name, load, start, summarize(out)


def agentx_job(job):
    """One AgentX replay (the held-out test sessions on session lanes): steady-state mean TTFT, prompt
    length, prefix hit rate and cached prefix given up."""
    key, seed = job
    _, _, policy, topology = next(c for c in mbx.CONFIGS if c[0] == key)
    out = sim.run(str(ts.TEST), policy, topology=topology, lanes=mbx.LANES, trace_format="weka",
                  agentic_profile=ts.PROFILE, agentic_warmup=True, kv_event_lag_ms=ts.LAG_MS, snapshot_seed=seed,
                  workdir=WORK / f"agentx_{key}_s{seed}")
    t0 = min(r["arrival_ms"] for r in out["requests"])
    steady = [r for r in out["requests"]
              if r["arrival_ms"] - t0 >= ts.STEADY_FROM_S * 1e3 and r["ttft_ms"] is not None]
    return key, seed, {"ttft_ms": float(np.mean([r["ttft_ms"] for r in steady])),
                       "prompt_k": float(np.mean([r["input_length"] for r in steady])) / 1e3, **reuse(steady)}


# --- Display helpers ----------------------------------------------------------------------------

def step_header(n: int, key: str, title: str, pause: bool):
    if pause:
        console.input(f"\n[dim]Enter for step {n} ({key})[/]")
    console.print()
    console.rule(f"[bold cyan]Step {n}[/]  [bold]{title}[/]", style="cyan")


def change(v: float, digits: int = 1) -> Text:
    """A change vs the default router: negative (faster) is green, positive red."""
    style = "bold green" if v < -0.5 else "bold red" if v > 0.5 else "yellow"
    return Text(f"{v:+.{digits}f}%", style=style)


def better(v: float, ref: float | None, lower: bool, text: str) -> Text:
    if ref is None:
        return Text(text)
    good = v < ref if lower else v > ref
    return Text(text, style="bold green" if good else "bold red")


def bar(value: float, full: float, width: int, color: str) -> Text:
    filled = min(value / full, 1.0) * width if full > 0 else 0.0
    n = int(filled)
    part = " ▏▎▍▌▋▊▉"[int((filled - n) * 8)] if n < width else ""
    t = Text("█" * n + part, style=color)
    t.append("·" * (width - len(t.plain)), style="grey30")
    t.append("▸" if value > full else " ", style=f"bold {color}")
    return t


GIVEN_UP = "given up: prompt tokens cached on another worker than the chosen one, % of the tokens prefilled"

_PLOT_LOCK = threading.Lock()


def _plot(width: int, height: int, draw) -> Text:
    with _PLOT_LOCK:  # plotext keeps global state; the live display renders from its own thread
        plt.clear_figure()
        plt.theme("clear")
        plt.plotsize(width, height)
        draw()
        return Text.from_ansi(plt.build())


def compare_table(title: str, names: list[str], labels: dict, res: dict, loads: list, capacity: int | None) -> Table:
    """Each router at each load, mean over the held-out windows: TTFT change against the default
    router, prefix hit rate and cached prefix given up."""
    t = Table(box=box.ROUNDED, header_style="bold", title=title, title_style="bold")
    for c, j in (("load", "left"), ("router", "left"), ("mean TTFT", "right"), ("mean", "right"), ("p90", "right"),
                 ("p99", "right"), ("prefix hit", "right"), ("given up", "right")):
        t.add_column(c, justify=j, no_wrap=True)
    for load in loads:
        for n in names:
            cur = [res[(n, load, s)] for s in mmb.STARTS]
            base = [res[("kv_default", load, s)] for s in mmb.STARTS]
            chg = lambda k: 100 * np.mean([c["metrics"][k] / b["metrics"][k] - 1 for c, b in zip(cur, base)])
            cells = [Text("—", style="dim")] * 3 if n == "kv_default" else \
                [change(chg(k)) for k in ("mean_ttft_ms", "p90_ttft_ms", "p99_ttft_ms")]
            where = f"{load}x ({100 * load / capacity:.0f}%)" if capacity else f"{load}x"
            t.add_row(where, labels[n], f"{np.mean([c['ttft'] for c in cur]):.0f} ms", *cells,
                      f"{100 * np.mean([c['hit'] for c in cur]):.1f}%",
                      f"{100 * np.mean([c['given_up'] for c in cur]):.1f}%")
        if load != loads[-1]:
            t.add_section()
    t.caption = GIVEN_UP
    t.caption_style = "dim"
    return t


# --- Step: train ----------------------------------------------------------------------------------

def train_charts(curves: list[tuple[list, list]], epochs: int, rows: list[dict], ref: dict | None,
                 width: int) -> Table:
    """Left: loss per epoch, rounds side by side. Right: the validation window's prefix hit rate per round."""
    left_w = max(50, int(0.6 * min(width, 160)))
    right_w = max(30, min(width, 160) - left_w - 2)

    def loss():
        x0 = 0
        for k, (tr, va) in enumerate(curves):
            xs = list(range(x0 + 1, x0 + len(tr) + 1))
            if xs:
                plt.plot(xs, tr, color="cyan", label="train" if k == 0 else None, marker="braille")
                plt.plot(xs, va, color="magenta", label="validation" if k == 0 else None, marker="braille")
            if k:
                plt.vline(x0 + 0.5, color="gray")
            x0 += epochs
        plt.xlim(1, max(x0, 2))
        if curves and curves[0][0]:
            plt.yscale("log")  # the first epoch's loss would flatten the rest
        plt.title("Loss: squared error of log TTFT per epoch, log scale (| = new round)")
        plt.xlabel("epoch")

    def hits():
        vals = [100 * r["hit"] for r in rows]
        base = [100 * ref["hit"]] if ref else []
        n = max(len(curves), 2)
        if vals:
            plt.plot([r["round"] for r in rows], vals, color="green", marker="●", label="MLP router")
        if ref:
            plt.plot([-0.3, n - 0.7], base * 2, color="gray", label="default router")
        if vals or base:
            plt.ylim(min(vals + base) - 1, max(vals + base) + 1)
        plt.xticks(list(range(n)))
        plt.xlim(-0.3, n - 0.7)
        plt.title("Validation prefix hit rate (%)")
        plt.xlabel("round")

    grid = Table.grid(padding=(0, 2))
    grid.add_row(_plot(left_w, 16, loss), _plot(right_w, 16, hits))
    return grid


def rounds_table(rows: list[dict], ref: dict | None) -> Table:
    t = Table(box=box.ROUNDED, header_style="bold", title="After each round: replay of the validation window",
              title_style="bold")
    for c in ("round", "ε", "decisions", "train loss", "val loss", "val R²", "prefix hit", "mean TTFT"):
        t.add_column(c, justify="right", no_wrap=True)
    if ref:
        t.add_row("[dim]default router[/]", "", "", "", "", "", f"{100 * ref['hit']:.1f}%", f"{ref['ttft']:.0f} ms")
    else:
        t.add_row("[dim]default router[/]", "", "", "", "", "", "[dim]…[/]", "")
    for r in rows:
        t.add_row(str(r["round"]), f"{r['eps']:.1f}", f"{r['samples']:,}", f"{r['train']:.4f}", f"{r['val']:.4f}",
                  f"{r['r2']:.3f}", better(r["hit"], ref and ref["hit"], False, f"{100 * r['hit']:.1f}%"),
                  better(r["ttft"], ref and ref["ttft"], True, f"{r['ttft']:.0f} ms"))
    return t


def step_train(args, pool) -> dict:
    val = sim.slice_trace(TRACE, VAL, 8000, 4000)
    ref_future = pool.submit(val_job, ("kv_default", None, str(val), TRAIN_SPEED, P))
    console.print(f"[dim]at the chosen split {P}P/{D}D · training window: requests 0-8,000 at {TRAIN_SPEED}x "
                  f"({100 * TRAIN_SPEED / args.capacity:.0f}% of capacity) · validation window: requests 8,000-12,000 · "
                  "MLP: features of each candidate worker → 32 → 32 → predicted log TTFT[/]")
    xs, ys, rows, curves = [], [], [], []
    behavior = sim.heuristic_params()
    st = {"ref": None, "msg": Text("")}
    spinner = Spinner("dots", style="cyan")

    def screen():
        line = Table.grid(padding=(0, 1))
        line.add_row(spinner, st["msg"])
        return Group(train_charts(curves, args.epochs, rows, st["ref"], console.width), line,
                     rounds_table(rows, st["ref"]))

    def say(*parts):
        st["msg"] = Text.assemble(*parts)

    with Live(console=console, refresh_per_second=8, get_renderable=screen):
        for k in range(args.rounds):
            eps = 0.3 if k == 0 else 0.1
            who = "a hand-written cost (uncached + queued prefill)" if k == 0 else f"the round-{k - 1} MLP"
            say((f"round {k} ", "bold"), ("collect: ", "bold yellow"),
                f"routing the training window with {who}; a random worker {100 * eps:.0f}% of the time; "
                "logging every decision")
            res = sim.run_logged(TRAIN_TRACE, {**behavior, "epsilon": eps, "seed": k},
                                 WORK / f"decisions_round{k}.jsonl", name=f"collect{k}",
                                 topology=sim.Topology(P, D), speed=TRAIN_SPEED, workdir=WORK / "train")
            x, y, _ = sim.join_log(res)
            xs.append(np.array(x))
            ys.append(np.log(np.array(y)))
            curves.append(([], []))
            n = sum(len(a) for a in xs)

            def on_epoch(e, tr, va):
                curves[-1][0].append(tr)
                curves[-1][1].append(va)
                say((f"round {k} ", "bold"), ("fit: ", "bold cyan"),
                    f"epoch {e}/{args.epochs} on {n:,} decisions × {xs[0].shape[1]} features · ",
                    (f"train {tr:.4f}", "cyan"), " · ", (f"validation {va:.4f}", "magenta"))

            say((f"round {k} ", "bold"), ("fit: ", "bold cyan"), f"{n:,} decisions")
            params, hist = mlp.fit(np.concatenate(xs), np.concatenate(ys), hidden=(32, 32), epochs=args.epochs,
                                   seed=0, on_epoch=on_epoch)
            say((f"round {k} ", "bold"), ("validate: ", "bold green"),
                "replaying the validation window with the new router")
            v = val_job((f"r{k}", params, str(val), TRAIN_SPEED, P))
            st["ref"] = st["ref"] or ref_future.result()
            rows.append({"round": k, "eps": eps, "samples": n, "train": hist["train_mse"][-1],
                         "val": hist["val_mse"][-1], "r2": hist["val_r2"], **v})
            behavior = params
        say(("done ", "bold green"), f"{args.rounds} rounds")
    MODEL.write_text(json.dumps(params))
    console.print("[dim]DAgger: each round collects with the latest model and retrains on all data so far, "
                  "so the data covers the states the learned router itself creates.[/]")
    return params


# --- Watching routers decide ------------------------------------------------------------------------

COLS = (("prefill", "left", 7), ("queued prefill", "left", 14), ("reqs", "right", 4), ("cached prefix", "left", 13),
        ("cost", "right", 8))
DECODE_KV = 16_384 * sim.MOCKER_BLOCK_SIZE  # mocker default KV capacity per worker, tokens


class DecodeTimeline:
    """Every decode worker's state at a time, rebuilt from one replay's request records: requests in
    decode (admitted, not finished) and the KV they hold (prompt plus tokens generated so far)."""

    def __init__(self, requests: list[dict], workers: int):
        rs = [r for r in requests if r["decode_worker"] is not None and r["decode_admit_ms"] is not None]
        self.workers = workers
        self.w = np.array([r["decode_worker"] for r in rs])
        self.start = np.array([r["decode_admit_ms"] for r in rs], dtype=float)
        self.first = np.array([r["first_token_ms"] if r["first_token_ms"] is not None else r["decode_admit_ms"]
                               for r in rs], dtype=float)
        self.end = np.array([np.inf if r["done_ms"] is None else r["done_ms"] for r in rs], dtype=float)
        self.isl = np.array([r["input_length"] for r in rs], dtype=float)
        self.osl = np.array([r["output_length"] or 0 for r in rs], dtype=float)
        self.by_uuid = {r["uuid"]: r for r in requests}

    def at(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        on = (self.start <= t) & (t < self.end)
        span = np.maximum(self.end - self.first, 1e-9)
        done = np.clip((t - self.first) / span, 0.0, 1.0)
        kv = self.isl + self.osl * np.where(np.isfinite(span), done, 0.0)
        reqs = np.bincount(self.w[on], minlength=self.workers)
        held = np.bincount(self.w[on], weights=kv[on], minlength=self.workers) / 1e3
        return reqs, held


def decode_strip(timeline: DecodeTimeline, rid: str) -> Table:
    """The decode workers in one block: requests decoding and the share of KV capacity in use on
    each, at the moment the request was routed; ▸ marks the request's decode worker."""
    r = timeline.by_uuid.get(rid)
    reqs, held = timeline.at(r["arrival_ms"] if r else 0.0)
    pick = r["decode_worker"] if r else None
    n = timeline.workers
    width = max(3, min(5, 61 // n))
    t = Table.grid(padding=(0, 0))
    t.add_column(width=8, no_wrap=True)
    for _ in range(n):
        t.add_column(width=width, justify="center", no_wrap=True)
    used = 100 * held * 1e3 / DECODE_KV
    on = lambda j: "bold white on dark_blue" if j == pick else None
    color = lambda u: "green3" if u < 50 else "yellow" if u < 80 else "red"
    t.add_row(Text("decode", style="bold"),
              *[Text(("▸" if j == pick else "") + f"D{j:02d}", style=on(j) or "bold") for j in range(n)])
    t.add_row(Text("reqs", style="dim"), *[Text(f"{reqs[j]}", style=on(j)) for j in range(n)])
    t.add_row(Text("KV used", style="dim"), *[Text(f"{used[j]:.0f}%", style=on(j) or color(used[j])) for j in range(n)])
    return t


def decision_panel(d: dict, run: dict, tally: dict, decode: Table) -> Panel:
    """One routing decision: the prefill workers the router chose among (the same columns for every
    router; only the cost's unit differs), then the decode workers."""
    rows = sorted(range(len(d["workers"])), key=lambda i: d["workers"][i])
    cached = [d["features"][i][F["cached_k"]] for i in range(len(d["workers"]))]
    best, isl, chosen, costs = max(cached), d["features"][0][F["isl_k"]], d["chosen"], d["costs"]
    known = [c for c in costs if c < 500]
    cmin, cmax = (min(known), max(known)) if known else (0.0, 1.0)
    t = Table(box=box.SIMPLE_HEAD, padding=(0, 1), header_style="bold", show_edge=False)
    for c, j, w in COLS:
        t.add_column(c, justify=j, no_wrap=True, width=w)
    given_up = best - cached[chosen]  # the router's view: cached prefix left on another worker
    for i in rows:
        f = d["features"][i]
        mark = Text("★", style="bold yellow") if best > 0 and cached[i] >= best - 1e-9 else Text(" ")
        pick = Text("▶", style="bold white") if i == chosen else Text(" ")
        cost = Text(run["fmt"](costs[i]), style="bold green" if costs[i] - cmin <= 0.1 * (cmax - cmin) + 1e-9 else "grey62")
        t.add_row(Text.assemble(pick, mark, Text(f"P{d['workers'][i]:02d}", style="bold")),
                  bar(f[F["prefill_load_k"]], 64.0, 10, "orange1"), Text(f"{f[F['active_requests']]:.0f}"),
                  bar(cached[i], isl, 11, "green3"), cost,
                  style=("on dark_red" if given_up > 1e-9 else "on dark_green") if i == chosen else None)
    tally["prefilled"] += isl - cached[chosen]
    tally["given_up"] += given_up
    tally["n"] += 1
    now = Text.assemble(("now      ", "dim"), (f"prefill {isl - cached[chosen]:.1f}k", "bold"), (" · ", "dim"),
                        (f"cached prefix given up {given_up:.1f}k", "bold red" if given_up > 1e-9 else "green3"))
    share = 100 * tally["given_up"] / max(tally["prefilled"], 1e-9)
    so_far = Text.assemble(("so far   ", "dim"), bar(share, 50.0, 16, "red"),
                           (f" given up {share:.0f}% · prefill {tally['prefilled'] / tally['n']:.2f}k/req", "dim"))
    return Panel(Group(t, decode, now, so_far), title=f"[bold {run['color']}]{run['title']}[/]",
                 subtitle=f"[dim]cost = {run['unit']}[/]", border_style=run["color"], padding=(0, 1), width=73)


def watch(args, pool, runs: list[dict]):
    """Replay the validation window with two routers, logging every decision, then show the same
    requests' decisions side by side and the whole run's TTFT, hit rate and cached prefix given up."""
    if not VAL.exists():
        sim.slice_trace(TRACE, VAL, 8000, 4000)
    with console.status(f"replaying the validation window at {args.watch_load}x with both routers, logging every "
                        "decision"):
        out = list(pool.map(watch_job, [(r["key"], r["params"], r.get("router_kwargs", {}), str(VAL), args.watch_load, P)
                                         for r in runs]))
    logs = []
    for res in out:
        last = {}
        for line in open(res["log"]):
            e = json.loads(line)
            last[e["rid"]] = e
        logs.append(last)
    order = [rid for rid in logs[0] if rid in logs[1]][args.watch_from:args.watch_from + args.decisions]
    timelines = [DecodeTimeline(res["requests"], D) for res in out]
    tallies = [dict.fromkeys(["prefilled", "given_up", "n"], 0.0) for _ in runs]
    console.print("[dim]one frame per request · prefill workers P: ▶ the router's pick (row green: it caches the most "
                  "of the prompt, red: it gives up cached prefix), ★ the workers caching most of the prompt, the "
                  "lowest cost wins · decode workers D: the request's KV goes to the highlighted one[/]")

    def frame(n, rid):
        isl = logs[0][rid]["features"][0][F["isl_k"]]
        head = Text.assemble(("request ", "dim"), (f"{n + 1}/{len(order)}", "bold"), ("  ·  prompt ", "dim"),
                             (f"{isl:.1f}k tokens", "bold"),
                             (f"  ·  {args.watch_load}x load · {P} prefill + {D} decode workers", "dim"))
        grid = Table.grid(padding=(0, 1))
        grid.add_row(*[decision_panel(log[rid], run, tally, decode_strip(tl, rid))
                       for log, res, run, tally, tl in zip(logs, out, runs, tallies, timelines)])
        return Group(head, grid)

    with Live(console=console, refresh_per_second=max(args.fps, 4)) as live:
        for n, rid in enumerate(order):
            live.update(frame(n, rid))
            time.sleep(1.0 / args.fps)
    console.print()
    t = Table(box=box.ROUNDED, header_style="bold", title=f"Whole validation window at {args.watch_load}x",
              caption=GIVEN_UP, caption_style="dim")
    for c in ("router", "mean TTFT", "prefix hit", "given up"):
        t.add_column(c, justify="left" if c == "router" else "right", no_wrap=True)
    ref = out[0]
    for run, res in zip(runs, out):
        r = None if res is ref else ref
        t.add_row(run["title"], better(res["ttft"], r and r["ttft"], True, f"{res['ttft']:.0f} ms"),
                  better(res["hit"], r and r["hit"], False, f"{100 * res['hit']:.1f}%"),
                  better(res["given_up"], r and r["given_up"], True, f"{100 * res['given_up']:.1f}%"))
    console.print(t)


DEFAULT_RUN = {"key": "default", "title": "Dynamo default router", "color": "grey70",
               "unit": "queued prefill + uncached + KV, k tokens", "fmt": lambda c: f"{c:.1f}"}


def mlp_model(params: dict | None) -> tuple[dict, str]:
    """The MLP router: trained in this run, else by the last `train` run, else the study's model."""
    if params is not None:
        return params, "MLP router (just trained)"
    if MODEL.exists():
        return json.loads(MODEL.read_text()), "MLP router (last trained)"
    return json.loads(STUDY_MODEL.read_text()), "MLP router (the study's)"


def step_watch(args, pool, params: dict | None):
    params, title = mlp_model(params)
    watch(args, pool, [{**DEFAULT_RUN, "params": ts.default_equivalent()},
                       {"key": "mlp", "title": title, "color": "cyan", "params": params,
                        "unit": "predicted TTFT, ms", "fmt": lambda c: f"{np.exp(c):.0f}"}])


# --- Step: load ------------------------------------------------------------------------------------

class PrefillTimeline:
    """Every prefill worker's load at a time, two ways, rebuilt from one replay's request records: what
    the default router counts (a request's uncached tokens, in full, from routing until its prefill
    ends) and what is actually left (the same tokens less the part already computed, at a steady
    rate between prefill start and end)."""

    def __init__(self, requests: list[dict], workers: int):
        rs = [r for r in requests if r["prefill_worker"] is not None and r["prefill_admit_ms"] is not None
              and r["prefill_done_ms"] is not None]
        self.workers = workers
        self.w = np.array([r["prefill_worker"] for r in rs])
        self.routed = np.array([r["arrival_ms"] + (r["queue_wait_ms"] or 0.0) for r in rs], dtype=float)
        self.admit = np.array([r["prefill_admit_ms"] for r in rs], dtype=float)
        self.done = np.array([r["prefill_done_ms"] for r in rs], dtype=float)
        self.uncached = np.array([r["input_length"] - r["reused_input_tokens"] for r in rs], dtype=float) / 1e3

    def at(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        on = (self.routed <= t) & (t < self.done)
        computed = np.clip((t - self.admit) / np.maximum(self.done - self.admit, 1e-9), 0.0, 1.0)
        counted = np.bincount(self.w[on], weights=self.uncached[on], minlength=self.workers)
        left = np.bincount(self.w[on], weights=(self.uncached * (1 - computed))[on], minlength=self.workers)
        return counted, left


MISLED_K = 8.0  # about one prefill chunk


def excess(counted: np.ndarray, left: np.ndarray) -> float:
    """Prefill left on the worker that looks least loaded, beyond the freest worker's, k tokens."""
    return float(left[int(np.argmin(counted))] - left.min())


def load_frame(tl: PrefillTimeline, t: float, t0: float, load: float) -> Group:
    counted, left = tl.at(t)
    look, real = int(np.argmin(counted)), int(np.argmin(left))
    t_ = Table(box=box.SIMPLE_HEAD, padding=(0, 1), header_style="bold", show_edge=False)
    for c, j in (("prefill", "left"), ("the default router counts", "left"), ("k", "right"),
                 ("prefill actually left", "left"), ("k", "right"), ("phantom k", "right"), ("", "left")):
        t_.add_column(c, justify=j, no_wrap=True)
    for i in range(tl.workers):
        note = Text.assemble(("● looks least loaded " if i == look else "", "bold yellow"),
                             ("○ least left" if i == real else "", "bold green"))
        t_.add_row(Text(f"P{i:02d}", style="bold"), bar(counted[i], 64.0, 20, "orange1"), f"{counted[i]:.1f}",
                   bar(left[i], 64.0, 20, "green3"), f"{left[i]:.1f}",
                   Text(f"{counted[i] - left[i]:.1f}", style="red" if counted[i] - left[i] > 1 else "grey50"), note)
    total, rest = counted.sum(), left.sum()
    head = Text.assemble(("t = ", "dim"), (f"{(t - t0) / 1e3:5.1f} s", "bold"), (f"  ·  {load:g}x load · default router",
                                                                                   "dim"))
    foot = Text.assemble(("all prefill workers: counted ", "dim"), (f"{total:.0f}k", "bold orange1"), (" · left ", "dim"),
                         (f"{rest:.0f}k", "bold green3"), (" · already computed: ", "dim"),
                         (f"{100 * (total - rest) / max(total, 1e-9):.0f}%", "bold red"))
    if excess(counted, left) > MISLED_K:
        foot.append("   the least-loaded-looking worker is not the freest one", style="bold yellow")
    return Group(head, t_, foot)


def step_load(args, pool):
    if not VAL.exists():
        sim.slice_trace(TRACE, VAL, 8000, 4000)
    with console.status(f"replaying the validation window at {args.watch_load}x with the default router"):
        requests = pool.submit(load_job, (str(VAL), args.watch_load, P)).result()
    tl = PrefillTimeline(requests, P)
    arrivals = sorted(r["arrival_ms"] for r in requests)
    t0 = arrivals[0]
    start = arrivals[min(args.watch_from, len(arrivals) - 1)]
    console.print("[dim]each prefill worker, moment by moment: [orange1]orange[/] = the load the default router counts "
                  "(an in-flight prefill in full until it ends), [green3]green[/] = the prefill actually left; "
                  "the gap is phantom load[/]")
    with Live(console=console, refresh_per_second=max(args.fps, 4)) as live:
        for k in range(args.decisions):
            live.update(load_frame(tl, start + k * args.load_step_ms, t0, args.watch_load))
            time.sleep(1.0 / args.fps)
    console.print()
    # The whole window after the cold start, every 50 ms.
    ts_ = np.arange(start, arrivals[-1], 50.0)
    views = [tl.at(t) for t in ts_]
    counted = sum(c.sum() for c, _ in views)
    left = sum(l.sum() for _, l in views)
    extra = np.array([excess(c, l) for c, l in views])
    console.print(Panel(
        f"• over the window, [bold red]{100 * (counted - left) / counted:.0f}%[/] of the prefill load the default router "
        "counts is already computed\n"
        f"• at [bold yellow]{100 * np.mean(extra > MISLED_K):.0f}%[/] of moments, the worker that looks least loaded has "
        f"at least {MISLED_K:.0f}k more prefill left than the freest worker (median {np.median(extra):.0f}k more)\n"
        "• so the router can give up a cached prefix to avoid a worker that is almost done; the MLP's load features "
        "use the same count\n"
        "• the fix, [bold]progress-aware load[/]: count only what is left (Dynamo's `ais` load model; this project "
        "adds its replay estimator)\n"
        "• next step: does it explain the MLP's gain?",
        title="[bold]Phantom load[/]", border_style="red", padding=(0, 1)))


# --- Steps: split, screen ---------------------------------------------------------------------------

def step_split(args, pool) -> int:
    train = [WINDOWS / "train_window_0.jsonl", WINDOWS / "train_window_4000.jsonl"]
    rates = [22, 23, 24, 25, 26, 27, 28]
    splits = [16, 18, 20]
    jobs = [(p, v, w) for p in splits for v in rates for w in train]
    with console.status(f"sweeping {len(splits)} splits x {len(rates)} loads x 2 training windows ({len(jobs)} replays)"):
        res = list(pool.map(split_job, jobs))
    t = Table(box=box.ROUNDED, header_style="bold", title=f"Prefill/decode split of {TOTAL} workers, default router")
    for c, j in (("split", "left"), ("highest stable load", "right"), ("saturates first", "left")):
        t.add_column(c, justify=j)
    best_rate = {}
    for p in splits:
        ok = [v for v in rates if all(r["growth"] < STABLE_GROWTH and r["complete"] for r in res if r["p"] == p and r["rate"] == v)]
        best = max(ok, default=None)
        over = min((v for v in rates if v not in ok and (best is None or v > best)), default=None)
        best_rate[p] = best or 0
        side = ""
        if best and over:
            avg = lambda v, k: np.mean([r[k] for r in res if r["p"] == p and r["rate"] == v])
            pre, dec = avg(over, "pre") - avg(best, "pre"), avg(over, "dec") - avg(best, "dec")
            side = "both" if min(pre, dec) >= 0.5 * max(pre, dec) else ("prefill" if pre > dec else "decode")
        t.add_row(f"{p}P/{TOTAL - p}D", f"{best}x" if best else f"<{rates[0]}x", side)
    pick = max(splits, key=lambda p: best_rate[p])
    for i, p in enumerate(splits):
        if p == pick:
            t.rows[i].style = "bold green"
    console.print(t)
    console.print(f"[dim]stable: TTFT of the last fifth of arrivals < {STABLE_GROWTH}x the first fifth, all requests "
                  f"done.[/] [bold]{pick}P/{TOTAL - pick}D carries the most load ({best_rate[pick]}x): the routers are "
                  "trained and screened there.[/]")
    return pick, best_rate[pick]


def mooncake_summary(res: dict, load: int, capacity: int) -> dict:
    """The Mooncake side of the two-workload comparison: default router vs the best setting."""
    mean = lambda n, k: float(np.mean([res[(n, load, s)][k] for s in mmb.STARTS]))
    return {"where": f"Mooncake tool-agent, {P}P/{D}D, {load}x ({100 * load / capacity:.0f}% cap.)",
            "default": mean("kv_default", "given_up"), "improved": mean("progress_queue_wspt", "given_up"),
            "change": 100 * np.mean([res[("progress_queue_wspt", load, s)]["ttft"] / res[("kv_default", load, s)]["ttft"] - 1
                                     for s in mmb.STARTS])}


def step_screen(args, pool):
    """The MLP's gain against the default router, then where it comes from: the same comparison with
    progress-aware load, then with the router queue in WSPT order, where the MLP is retrained. Uses the
    study's MLP (the full training run), not one trained in the demo, so the numbers are the report's."""
    capacity = args.capacity
    mlp_sel = sim.learned("study_mlp", json.loads(STUDY_MODEL.read_text())).selection
    system_sel = sim.learned("demo_mlp_system", json.loads(SYSTEM_MODEL.read_text())).selection
    prog, wspt = mmb.PROG, {**mmb.PROG, **mmb.QUEUE}
    policies = {
        "kv_default": mmb.POLICIES["kv_default"],
        "mlp": sim.Policy("study_mlp", selection=mlp_sel),
        "progress": mmb.POLICIES["progress"],
        "mlp_progress": sim.Policy("study_mlp_progress", selection=mlp_sel, router_kwargs=prog),
        "progress_queue_wspt": mmb.POLICIES["progress_queue_wspt"],
        "mlp_system": sim.Policy("demo_mlp_system", selection=system_sel, router_kwargs=wspt),
    }
    labels = {"kv_default": "Dynamo default router", "mlp": "MLP router (the study's)",
              "progress": "Default + progress-aware load", "mlp_progress": "MLP + progress-aware load",
              "progress_queue_wspt": "Default + progress-aware load + WSPT queue",
              "mlp_system": "MLP retrained in that system (the study's)"}
    jobs = [(n, pol, l, s, P) for n, pol in policies.items() for l in args.loads for s in mmb.STARTS]
    with console.status(f"replaying 5 held-out windows with each router ({len(jobs)} replays)"):
        res = {(n, l, s): r for n, l, s, r in pool.map(screen_job, jobs)}
    console.print(compare_table(f"Routers at {P}P/{D}D (5 held-out windows), change vs the default router",
                                list(policies), labels, res, args.loads, capacity))

    load = max(args.loads)
    chg = {n: 100 * np.mean([res[(n, load, s)]["ttft"] / res[("kv_default", load, s)]["ttft"] - 1 for s in mmb.STARTS])
           for n in policies}
    hit = {n: 100 * np.mean([res[(n, load, s)]["hit"] for s in mmb.STARTS]) for n in policies}
    pct = lambda n: f"[bold]{chg[n]:+.0f}%[/]"
    tie = lambda a, b: abs(chg[a] - chg[b]) < 3
    lines = [f"• at {load}x ({100 * load / capacity:.0f}% of capacity), mean TTFT vs the default router, prefix hit "
             f"{hit['kv_default']:.1f}% for the default:"]
    for n in list(policies)[1:]:
        lines.append(f"  {labels[n]:<46} {pct(n):>16}   prefix hit {hit[n]:.1f}%")
    if chg["mlp"] < -3:
        lines.append("• the MLP " + ("gains about as much as" if tie("mlp", "progress") else
                                     "gains less than" if chg["mlp"] > chg["progress"] else "gains more than")
                     + " fixing the load count alone: " + ("much of its gain is routing around phantom load"
                                                          if chg["mlp"] >= chg["progress"] - 3 else
                                                          "it learned more than the load fix"))
    else:
        lines.append("• the MLP does not beat the default router here")
    if chg["mlp_progress"] < chg["mlp"] - 3:
        lines.append("• the same MLP gains more with progress-aware load: its load features used the phantom count too")
    lines.append("• in the system with the load fix and the WSPT queue, the retrained MLP "
                 + ("ties" if tie("mlp_system", "progress_queue_wspt") else
                    "beats" if chg["mlp_system"] < chg["progress_queue_wspt"] else "loses to")
                 + f" the default cost ({chg['mlp_system'] - chg['progress_queue_wspt']:+.0f} points)")
    lines += [f"• the WSPT queue moves prefix reuse little ({hit['progress']:.1f}% → {hit['progress_queue_wspt']:.1f}%) "
              f"but TTFT a lot ({pct('progress')} → {pct('progress_queue_wspt')}): the rest of the gain is "
              "[bold]queueing order[/]",
              "• check p99 before adopting WSPT; then run only the chosen setting on GPUs and compare"]
    console.print(Panel("\n".join(lines), title="[bold]How to read it[/]", border_style="green", padding=(0, 1)))
    return mooncake_summary(res, load, capacity)


# --- Step: agentx -----------------------------------------------------------------------------------

AGENTX = [("8p6d_default", "Dynamo default router"), ("8p6d_improved", "Progress-aware load + queue, WSPT, 64k bypass")]


def step_agentx(args, pool, mooncake: dict | None):
    seeds = list(range(args.agentx_seeds))
    console.print(f"[dim]{mbx.LANES} concurrent coding-agent sessions (held-out test sessions; subagents included) · "
                  "8P/6D: sized by KV capacity (working set ~82M tokens: 6 prefill workers are overloaded, 8 are "
                  "stable) · "
                  f"{len(seeds)} seeds · steady state from {ts.STEADY_FROM_S} s[/]")
    jobs = [(k, s) for k, _ in AGENTX for s in seeds]
    with console.status(f"replaying the AgentX sessions with each router ({len(jobs)} replays, ~1 min)"):
        pending = pool.map(agentx_job, jobs)
        if mooncake is None:  # played on its own: replay the Mooncake side of the comparison too
            load = max(args.loads)
            mj = [(n, mmb.POLICIES[n], load, s, P) for n in ("kv_default", "progress_queue_wspt") for s in mmb.STARTS]
            mooncake = mooncake_summary({(n, l, s): r for n, l, s, r in pool.map(screen_job, mj)}, load, args.capacity)
        res = {(k, s): m for k, s, m in pending}
    t = Table(box=box.ROUNDED, header_style="bold", title="AgentX, 8P/6D: the default router and the better setting",
              title_style="bold", caption=f"steady-state requests · {GIVEN_UP}", caption_style="dim")
    for c, j in (("router", "left"), ("mean TTFT", "right"), ("change", "right"), ("prompt", "right"),
                 ("prefix hit", "right"), ("given up", "right"), ("", "left")):
        t.add_column(c, justify=j, no_wrap=True)
    rows = {}
    for key, label in AGENTX:
        m = {k: np.mean([res[(key, s)][k] for s in seeds]) for k in ("ttft_ms", "prompt_k", "hit", "given_up")}
        chg = 100 * np.mean([res[(key, s)]["ttft_ms"] / res[("8p6d_default", s)]["ttft_ms"] - 1 for s in seeds])
        rows[key] = {**m, "change": chg}
        t.add_row(label, f"{m['ttft_ms']:.0f} ms", Text("—", style="dim") if key == "8p6d_default" else change(chg),
                  f"{m['prompt_k']:.0f}k", f"{100 * m['hit']:.1f}%", f"{100 * m['given_up']:.1f}%",
                  bar(100 * m["given_up"], 50.0, 20, "red"))
    console.print(t)

    def reason(before: float, after: float) -> Text:
        if before >= 0.25:
            return Text(f"cache: {100 * before:.0f}% of the prefill was cached elsewhere; the fix wins back "
                        f"{100 * (before - after):.0f} points", style="red")
        return Text(f"load and queueing: only {100 * before:.0f}% to win back from the cache", style="orange1")

    cmp = Table(box=box.ROUNDED, header_style="bold", title="Two workloads, two reasons routing helps",
                title_style="bold", caption="given up and TTFT change: default router → the better setting",
                caption_style="dim")
    for c, j in (("workload", "left"), ("given up", "right"), ("TTFT change", "right"), ("the gain comes from", "left")):
        cmp.add_column(c, justify=j, no_wrap=True)
    if mooncake:
        d, i = mooncake["default"], mooncake["improved"]
        cmp.add_row(mooncake["where"], f"{100 * d:.1f}% → {100 * i:.1f}%", change(mooncake["change"]), reason(d, i))
    d, i = rows["8p6d_default"]["given_up"], rows["8p6d_improved"]["given_up"]
    cmp.add_row("AgentX coding agents, 8P/6D", f"{100 * d:.1f}% → {100 * i:.1f}%", change(rows["8p6d_improved"]["change"]),
                reason(d, i))
    console.print(cmp)
    console.print(Panel(
        "• [bold]cached prefix given up[/] by the default router: how much recompute a better router can win back\n"
        "• [bold]load against capacity[/]: how much waiting a better queue order can remove\n"
        "• check both on a workload before choosing a router, then confirm only that choice on GPUs",
        title="[bold]What to check[/]", border_style="green", padding=(0, 1)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", nargs="*", help=f"steps to play, each also on its own (default: all): {' '.join(STEPS)}")
    ap.add_argument("--steps", default=None, help="the same as a comma-separated list")
    ap.add_argument("--pause", action="store_true", help="wait for Enter between steps")
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--watch-load", type=float, default=None, help="default: the capacity found by the split step")
    ap.add_argument("--watch-from", type=int, default=1500, help="first decision shown (skips the cold start)")
    ap.add_argument("--decisions", type=int, default=60)
    ap.add_argument("--fps", type=float, default=5)
    ap.add_argument("--load-step-ms", type=float, default=100, help="replay time between frames of the load step")
    ap.add_argument("--loads", type=int, nargs="+", default=[20, 27])
    ap.add_argument("--agentx-seeds", type=int, default=2)
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    steps = a.step or [s for s in (a.steps or ",".join(STEPS)).split(",") if s]
    unknown = set(steps) - set(STEPS)
    if unknown:
        raise SystemExit(f"unknown steps {sorted(unknown)}; choose from {STEPS}")
    WORK.mkdir(parents=True, exist_ok=True)
    if len(steps) > 1:
        console.print(Panel.fit(
            "[bold]Routing for agentic LLM serving[/]\n[dim]pick the topology · learn a router · watch it decide · "
            "find the phantom load · fix it and screen the settings[/]\n[dim]Mooncake tool-agent and AgentX traces (public) · "
            "Dynamo offline replay · mocker engines · no GPU[/]", border_style="cyan"))
    pool = ProcessPoolExecutor(a.jobs, mp_context=mp.get_context("spawn"))
    global P, D
    params, mooncake, a.capacity = None, None, 27  # without the split step: the study's split and its capacity
    watch_load = a.watch_load
    a.watch_load = watch_load or a.capacity
    titles = {"train": "Train the MLP router (DAgger), live", "watch": "Watch the routers decide, request by request",
              "load": "Phantom load: what the default router counts vs the prefill left",
              "split": "Pick the topology: the prefill/decode split",
              "screen": "Where the MLP's gain comes from: the load fix and the WSPT queue",
              "agentx": "Second scenario: AgentX coding agents, and the two workloads side by side"}
    for i, key in enumerate([s for s in STEPS if s in steps]):
        step_header(STEPS.index(key) + 1, key, titles[key], a.pause and i > 0)
        t0 = time.time()
        if key == "train":
            params = step_train(a, pool)
        elif key == "watch":
            step_watch(a, pool, params)
        elif key == "load":
            step_load(a, pool)
        elif key == "split":
            P, a.capacity = step_split(a, pool)
            D = TOTAL - P
            a.watch_load = watch_load or a.capacity
        elif key == "screen":
            mooncake = step_screen(a, pool)
        elif key == "agentx":
            step_agentx(a, pool, mooncake)
        console.print(f"[dim]({time.time() - t0:.0f} s)[/]")
    pool.shutdown()


if __name__ == "__main__":
    main()
