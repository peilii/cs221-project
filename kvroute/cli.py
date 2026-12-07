"""kvroute pipeline: collect routing data in replay, train the TTFT model, compare policies.

    python -m kvroute.cli pipeline --trace toolagent_trace.jsonl --out results/run1 --speed 16
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from kvroute import FEATURE_NAMES, mlp, report, sim


def _run_job(job: dict) -> dict:
    t0 = time.time()
    policy = job["policy"]
    result = sim.run(
        job["trace"],
        policy,
        topology=sim.Topology(job["prefill"], job["decode"]),
        speed=job.get("speed") or 1.0,
        concurrency=job.get("concurrency"),
        workdir=job["workdir"],
    )
    result["wall_s"] = time.time() - t0
    result.pop("requests")
    return result


def collect_round(args, trace: Path, params: dict, epsilon: float, round_idx: int, out: Path):
    log = out / f"decisions_round{round_idx}.jsonl"
    result = sim.run_logged(
        trace,
        {**params, "epsilon": epsilon, "seed": args.seed + round_idx},
        log,
        name=f"collect{round_idx}",
        router_kwargs=args.router_kwargs,
        topology=sim.Topology(args.prefill, args.decode),
        speed=args.speed,
        workdir=out / "work",
    )
    x, y, stats = sim.join_log(result)
    stats.update(round=round_idx, epsilon=epsilon, behavior_mean_ttft_ms=result["metrics"]["mean_ttft_ms"])
    return np.array(x), np.log(np.array(y)), stats


def pipeline(args) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    train_trace = sim.slice_trace(args.trace, out / "train_trace.jsonl", args.train_start, args.train_n)
    test_trace = sim.slice_trace(args.trace, out / "test_trace.jsonl", args.test_start, args.test_n)

    # Imitation-style data aggregation: round 0 explores around the hand-written additive cost;
    # later rounds explore around the latest learned model, so the data covers the states the
    # learned router actually visits.
    xs, ys, log = [], [], []
    behavior = sim.heuristic_params()
    models = {}
    for k in range(args.rounds):
        eps = args.epsilon0 if k == 0 else args.epsilon
        x, y, stats = collect_round(args, train_trace, behavior, eps, k, out)
        xs.append(x)
        ys.append(y)
        params, history = mlp.fit(
            np.concatenate(xs), np.concatenate(ys), hidden=tuple(args.hidden), epochs=args.epochs, seed=args.seed
        )
        stats.update(samples=int(sum(len(a) for a in xs)), val_r2=history["val_r2"])
        log.append(stats)
        print(json.dumps(stats), flush=True)
        models[f"learned_r{k + 1}"] = params
        behavior = params
    final_name = f"learned_r{args.rounds}"
    (out / "model.json").write_text(json.dumps(models[final_name]))
    (out / "collect_log.json").write_text(json.dumps(log, indent=1))
    report.plot_training(history, out)

    x_all, y_all = np.concatenate(xs), np.concatenate(ys)
    importance = report.permutation_importance(models[final_name], x_all, y_all, seed=args.seed)

    # Evaluate every policy on the held-out segment of the trace.
    policies = [sim.BASELINES[name] for name in args.baselines]
    if args.router_kwargs:
        policies.append(sim.Policy("kv_default_same_settings", router_kwargs=args.router_kwargs))
    policies += [sim.Policy(name, selection=sim.learned(name, params).selection, router_kwargs=args.router_kwargs)
                 for name, params in models.items()]
    speeds = args.eval_speeds or [args.speed]
    jobs = [
        dict(trace=str(test_trace), policy=p, speed=s, prefill=args.prefill, decode=args.decode,
             workdir=str(out / "work"))
        for s in speeds
        for p in policies
    ]
    with ProcessPoolExecutor(max_workers=args.jobs, mp_context=mp.get_context("spawn")) as pool:
        results = list(pool.map(_run_job, jobs))
    (out / "results.json").write_text(json.dumps(results, indent=1))

    # One logged run of the final policy on the test trace, for decision explanations.
    explain = sim.run_logged(
        test_trace, models[final_name], out / "decisions_test.jsonl", name="explain", router_kwargs=args.router_kwargs,
        topology=sim.Topology(args.prefill, args.decode), speed=args.speed, workdir=out / "work",
    )
    plots = report.plot_results(results, out)

    md = [
        f"# kvroute run: {out.name}\n",
        f"Topology {args.prefill}P/{args.decode}D mocker; trace `{Path(args.trace).name}`; "
        f"train requests {args.train_start}-{args.train_start + args.train_n}, "
        f"test requests {args.test_start}-{args.test_start + args.test_n}; "
        f"collection speed {args.speed:g}x; {args.rounds} collection rounds"
        + (f"; router settings for collection and the learned policies: `{json.dumps(args.router_kwargs)}`" if args.router_kwargs else "")
        + ".\n",
        "## Held-out comparison\n",
        report.markdown_table(results),
        "",
        *[f"![{p.stem}]({p.name})" for p in plots],
        "\n## Training\n",
        "| round | epsilon | samples | val R² | behavior mean TTFT ms |",
        "|---|---|---|---|---|",
        *[f"| {s['round']} | {s['epsilon']} | {s['samples']} | {s['val_r2']:.3f} | {s['behavior_mean_ttft_ms']:.0f} |" for s in log],
        "",
        "![training](training_curve.png)\n",
        "## What the model relies on (permutation importance, MSE increase)\n",
        "| feature | importance |",
        "|---|---|",
        *[f"| {k} | {v:.4f} |" for k, v in importance.items()],
        "\n## Sample decisions of the final policy (test trace)\n",
        report.explain_decisions(Path(explain["log_path"])),
    ]
    (out / "REPORT.md").write_text("\n".join(md))
    print(report.markdown_table(results))
    print(f"\nwrote {out / 'REPORT.md'}")


def evaluate(args) -> None:
    """Replay a frozen model and baselines on several trace windows and arrival rates."""
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model = json.loads(Path(args.model).read_text())
    policies = [sim.BASELINES[name] for name in args.baselines] + [sim.learned("learned", model)]
    # Open-loop loads are arrival speedups; closed-loop loads are in-flight request counts.
    loads = [("speed", s, f"{s:g}x arrival rate") for s in (args.speeds or [])]
    loads += [("concurrency", c, f"concurrency {c} (closed loop)") for c in (args.concurrencies or [])]
    jobs = []
    for start in args.starts:
        window = sim.slice_trace(args.trace, out / f"window_{start}.jsonl", start, args.n)
        for key, value, _ in loads:
            for p in policies:
                jobs.append({"trace": str(window), "policy": p, key: value, "prefill": args.prefill,
                             "decode": args.decode, "workdir": str(out / "work"), "start": start,
                             "load": (key, value)})
    with ProcessPoolExecutor(max_workers=args.jobs, mp_context=mp.get_context("spawn")) as pool:
        results = list(pool.map(_run_job, jobs))
    for job, r in zip(jobs, results):
        r["window_start"] = job["start"]
        r["load"] = list(job["load"])
    (out / "results.json").write_text(json.dumps(results, indent=1))

    lines = [f"# kvroute evaluate: {Path(args.trace).name}, model {args.model}\n",
             "Each cell: value (change relative to `kv_default` in the same window). "
             "TTFT: lower is better. Throughput: higher is better.\n"]
    names = [p.name for p in policies]
    for key, value, label in loads:
        # Closed loop: steady-state tok/s, because whole-run averages include the drain tail.
        tput = ("steady_tok_s", "steady tok/s") if key == "concurrency" else ("total_tok_s", "total tok/s")
        for metric, unit, fmt in (("mean_ttft_ms", "mean TTFT", "{:.0f} ms"), (*tput, "{:.0f}")):
            lines += [f"\n## {label}: {unit}\n", "| window start | " + " | ".join(names) + " |",
                      "|" + "---|" * (len(names) + 1)]
            deltas = {n: [] for n in names}
            for start in args.starts:
                row = {r["policy"]: r["metrics"] for r in results
                       if r["load"] == [key, value] and r["window_start"] == start}
                base = row["kv_default"][metric]
                cells = []
                for n in names:
                    d = row[n][metric] / base - 1
                    deltas[n].append(d)
                    cells.append(f"{fmt.format(row[n][metric])} ({d * 100:+.1f}%)")
                lines.append(f"| {start} | " + " | ".join(cells) + " |")
            lines.append("| mean change | " + " | ".join(f"{np.mean(deltas[n]) * 100:+.1f}%" for n in names) + " |")
    (out / "EVAL.md").write_text("\n".join(lines))
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser(prog="kvroute")
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("evaluate", help="replay a frozen model and baselines on trace windows")
    e.add_argument("--trace", required=True)
    e.add_argument("--model", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--starts", type=int, nargs="+", required=True)
    e.add_argument("--n", type=int, default=4000)
    e.add_argument("--speeds", type=float, nargs="*", default=[], help="open-loop arrival speedups")
    e.add_argument("--concurrencies", type=int, nargs="*", default=[], help="closed-loop in-flight counts")
    e.add_argument("--prefill", type=int, default=20)
    e.add_argument("--decode", type=int, default=10)
    e.add_argument("--jobs", type=int, default=16)
    e.add_argument("--baselines", nargs="*", default=["kv_default", "two_tier", "least_loaded"])
    p = sub.add_parser("pipeline", help="collect, train, and compare in one run")
    p.add_argument("--trace", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--prefill", type=int, default=20)
    p.add_argument("--decode", type=int, default=10)
    p.add_argument("--speed", type=float, default=16.0, help="arrival speedup for collection")
    p.add_argument("--eval-speeds", type=float, nargs="*", default=None)
    p.add_argument("--train-start", type=int, default=0)
    p.add_argument("--train-n", type=int, default=6000)
    p.add_argument("--test-start", type=int, default=12000)
    p.add_argument("--test-n", type=int, default=6000)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--epsilon0", type=float, default=0.3)
    p.add_argument("--epsilon", type=float, default=0.1)
    p.add_argument("--hidden", type=int, nargs="*", default=[32, 32])
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--router-kwargs", type=json.loads, default={},
                   help='KvRouterConfig settings for collection and the learned policies, as JSON, '
                        'e.g. \'{"router_queue_threshold": 0.25}\'')
    p.add_argument(
        "--baselines", nargs="*", default=["round_robin", "least_loaded", "kv_default", "two_tier", "heuristic"]
    )
    args = ap.parse_args()
    if args.cmd == "pipeline":
        pipeline(args)
    elif args.cmd == "evaluate":
        evaluate(args)


if __name__ == "__main__":
    main()
