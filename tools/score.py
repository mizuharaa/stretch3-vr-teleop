"""Score a controller on a room task: N trials in RoomSim, one trial-log line each, k/n with a Wilson interval.

  uv run python -m tools.score --task fetch --controller idle --trials 5 --seed 0 --log data/trials/idle.jsonl
  uv run python -m tools.score --task fetch --controller waypoints --waypoints data/my_moves.json --trials 10 --seed 0

A controller is a callable (positions, images, t) -> Command, called once per tick at RoomSim.CONTROL_HZ;
t is sim seconds. Trial i uses seed S+i and robot start i % 5, and ends at success or --max-seconds of sim
time. A waypoint file is a JSON list of {"hold_s": float, "targets": {joint: value}} played open loop.
"""

import argparse
import json
import math
from pathlib import Path

from teleop.room import TASKS, RoomSim
from teleop.state import LIMITS, Command


def idle(positions, images, t) -> Command:
    return Command()


def waypoints(path):
    """Load and check a waypoint file; return a controller that holds waypoint i for its hold_s."""
    steps = json.loads(Path(path).read_text())
    if not isinstance(steps, list) or not steps:
        raise ValueError(f"{path}: expected a non-empty JSON list of waypoints")
    ends, t = [], 0.0
    for i, s in enumerate(steps):
        if not isinstance(s, dict) or not isinstance(s.get("targets"), dict):
            raise ValueError(f"{path}: waypoint {i}: expected {{\"hold_s\": float, \"targets\": {{joint: value}}}}")
        bad = set(s["targets"]) - set(LIMITS)
        if bad:
            raise ValueError(f"{path}: waypoint {i}: unknown joint(s) {sorted(bad)}; known: {list(LIMITS)}")
        if not isinstance(s.get("hold_s"), (int, float)) or not s["hold_s"] > 0:
            raise ValueError(f"{path}: waypoint {i}: hold_s must be a number > 0, got {s.get('hold_s')!r}")
        t += s["hold_s"]
        ends.append(t)

    def controller(positions, images, now) -> Command:
        for end, s in zip(ends, steps):
            if now < end:
                return Command(dict(s["targets"]))
        return Command()  # past the last waypoint: keep its targets

    return controller


def trial(sim, controller, max_seconds: float) -> tuple[bool, float]:
    """Tick until success or max_seconds of sim time; return (success, sim seconds)."""
    while sim.sim_time < max_seconds - 1e-9 and not sim.success():
        sim.send(controller(sim.positions(), sim.images(), sim.sim_time))
    return sim.success(), round(sim.sim_time, 6)


def _wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    # ponytail: duplicate of tools/evalstats.wilson until the lanes merge; delete then
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)  # clip float noise at k = 0 or k = n


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--task", choices=list(TASKS), required=True)
    ap.add_argument("--controller", choices=["idle", "waypoints"], required=True)
    ap.add_argument("--waypoints", metavar="FILE.json")
    ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-seconds", type=float, default=20.0, help="sim seconds per trial")
    ap.add_argument("--log", metavar="FILE.jsonl", help="append one trial-log line per trial")
    args = ap.parse_args(argv)
    if args.trials < 1:
        ap.error("--trials must be at least 1")

    if args.controller == "waypoints":
        if not args.waypoints:
            ap.error("--controller waypoints needs --waypoints FILE.json")
        try:
            controller, policy = waypoints(args.waypoints), Path(args.waypoints).stem
        except (OSError, ValueError) as e:
            ap.error(str(e))
    else:
        controller, policy = idle, "idle"

    log = Path(args.log) if args.log else None
    if log:
        log.parent.mkdir(parents=True, exist_ok=True)
    wins = 0
    for i in range(args.trials):
        seed, start = args.seed + i, i % 5
        sim = RoomSim(args.task, seed, start)
        try:
            ok, dur = trial(sim, controller, args.max_seconds)
        finally:
            sim.stop()
        wins += ok
        row = {
            "task": args.task, "policy": policy, "env": "sim", "trial": i, "seed": seed,
            "success": ok, "duration_s": dur, "note": f"start={start}",
        }
        print(json.dumps(row))
        if log:
            with log.open("a") as f:
                f.write(json.dumps(row) + "\n")
    lo, hi = _wilson(wins, args.trials)
    print(f"{args.task} {policy}: {wins}/{args.trials} success, Wilson 95% [{lo:.3f}, {hi:.3f}]")


if __name__ == "__main__":
    main()
