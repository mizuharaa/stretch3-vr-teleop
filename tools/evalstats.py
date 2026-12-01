"""Success rates with Wilson intervals, and sim-vs-real agreement, from trial logs.

A trial log is JSONL, one trial per line (the sim room writes them; real-robot trials are typed by hand):
  {"task": "fetch", "policy": "act_20k", "env": "real", "trial": 3, "seed": null, "success": true, "duration_s": 41.2, "note": ""}

  uv run python -m tools.evalstats summarize data/eval/*.jsonl
  uv run python -m tools.evalstats simreal data/eval/*.jsonl [--task fetch]
"""

import argparse
import glob
import json
import math
from collections import Counter
from pathlib import Path
from statistics import fmean

from scipy.stats import pearsonr

KEYS = ("task", "policy", "env", "trial", "seed", "success", "duration_s", "note")


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for k successes in n trials (95% at z = 1.96)."""
    if n <= 0:
        raise ValueError("n must be positive")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def read_trials(paths) -> list[dict]:
    trials = []
    # PowerShell does not expand wildcards, so do it here; a pattern with no match stays literal and errors below.
    paths = [p for arg in paths for p in (sorted(glob.glob(str(arg))) or [arg])]
    # A file named twice (a glob plus one of its matches, or two spellings of a path) is read once.
    paths = list({Path(p).resolve(): p for p in paths}.values())
    for path in paths:
        for i, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                t = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{i}: {e}") from e
            # Real trials are hand-written, so catch the typos that would silently change a rate.
            if missing := [k for k in KEYS if k not in t]:
                raise ValueError(f"{path}:{i}: missing {missing}")
            if t["env"] not in ("sim", "real"):
                raise ValueError(f"{path}:{i}: env must be 'sim' or 'real', got {t['env']!r}")
            if not isinstance(t["success"], bool):
                raise ValueError(f"{path}:{i}: success must be true or false, got {t['success']!r}")
            trials.append(t)
    return trials


def counts(trials) -> dict[tuple[str, str, str], tuple[int, int]]:
    """(policy, task, env) -> (successes, trials)."""
    n = Counter((t["policy"], t["task"], t["env"]) for t in trials)
    k = Counter((t["policy"], t["task"], t["env"]) for t in trials if t["success"])
    return {key: (k[key], n[key]) for key in sorted(n)}


def pearson(sim: list[float], real: list[float]) -> float:
    for name, rates in (("sim", sim), ("real", real)):
        if len(set(rates)) == 1:
            raise ValueError(f"the {name} rates are all equal, so Pearson r is undefined")
    return float(pearsonr(sim, real)[0])


def mmrv(real: list[float], sim: list[float]) -> float:
    """Mean maximum rank violation: for each policy, the largest real-rate gap to a policy that sim orders the other way."""
    n = len(real)
    return fmean(max(abs(real[i] - real[j]) * ((sim[i] < sim[j]) != (real[i] < real[j])) for j in range(n)) for i in range(n))


def compare(trials, task: str | None = None) -> tuple[list[str], list[str], list[float], list[float]]:
    """(tasks, policies, sim rates, real rates) over the policies that ran in both envs.

    Each policy's rate per env is the equal-weighted mean of its per-task rates over the tasks every
    compared policy has in both envs, so a task with more trials does not count for more.
    """
    rate = {key: k / n for key, (k, n) in counts(trials).items()}
    both = {(p, t) for p, t, env in rate if env == "sim" and (p, t, "real") in rate and task in (None, t)}
    policies = sorted({p for p, _ in both})
    tasks = sorted(set.intersection(*({t for q, t in both if q == p} for p in policies))) if policies else []
    if not tasks:
        raise ValueError("no task was run in both envs by every compared policy")
    if len(policies) < 3:
        raise ValueError(f"need at least 3 policies in both envs, got {len(policies)}: {policies}")
    sim = [fmean(rate[p, t, "sim"] for t in tasks) for p in policies]
    real = [fmean(rate[p, t, "real"] for t in tasks) for p in policies]
    return tasks, policies, sim, real


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("summarize").add_argument("logs", nargs="+")
    sr = sub.add_parser("simreal")
    sr.add_argument("logs", nargs="+")
    sr.add_argument("--task", help="compare this task only")
    args = ap.parse_args(argv)
    trials = read_trials(args.logs)

    if args.cmd == "summarize":
        print("policy  task  env  k  n  rate  95% Wilson")
        for (policy, task, env), (k, n) in counts(trials).items():
            lo, hi = wilson(k, n)
            print(f"{policy}  {task}  {env}  {k}  {n}  {k / n:.3f}  [{lo:.3f}, {hi:.3f}]")
        return

    try:
        tasks, policies, sim, real = compare(trials, args.task)
    except ValueError as e:
        raise SystemExit(str(e))
    print("tasks: " + ", ".join(tasks))
    print("policy  sim  real")
    for p, s, r in zip(policies, sim, real):
        print(f"{p}  {s:.3f}  {r:.3f}")
    print(f"MMRV = {mmrv(real, sim):.3f}")
    try:
        print(f"r = {pearson(sim, real):.3f}")
    except ValueError as e:
        raise SystemExit(str(e))


if __name__ == "__main__":
    main()
