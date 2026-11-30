"""Play a recorded episode's actions back into the MuJoCo sim and compare the joints with the recording.

  uv run python -m tools.replay episodes/ep_20261130_120000_000 [--headless]

Diagnostics only. The sim restarts from its default pose with its own physics clock, so this does not
reproduce the original simulator state; the differences show how far open-loop replay drifts.
"""

import argparse
import time

import numpy as np

from teleop.state import Command
from tools.episodes import load


def commands(data: dict):
    """(seconds since the first row, Command) per action row: joint targets by name plus base velocity."""
    t, names = data["t"], list(data["action_names"])
    for ti, row in zip(t, data["action"]):
        a = dict(zip(names, map(float, row)))
        base_v, base_w = a.pop("base_v"), a.pop("base_w")
        yield float(ti - t[0]), Command(a, base_v, base_w)


def replay(robot, data: dict, clock=time.monotonic, sleep=time.sleep) -> np.ndarray:
    """Send each row at its absolute deadline (start + t[i] - t[0]), reading positions just before the send,
    the same point teleop.run sampled the recorded state. Returns the positions read, one row per action."""
    start, got = clock(), []
    for dt, cmd in commands(data):
        wait = start + dt - clock()
        if wait > 0:  # a late tick goes out at once; the lateness is not carried into the next sleep
            sleep(wait)
        now = robot.positions()
        got.append([now[j] for j in data["state_names"]])
        robot.send(cmd)
    return np.array(got)


def diagnostics(data: dict, got: np.ndarray) -> dict[str, tuple[float, float]]:
    """Per joint: (max, mean) absolute difference between replayed and recorded positions."""
    diff = np.abs(got - data["state"])
    return {j: (float(diff[:, i].max()), float(diff[:, i].mean())) for i, j in enumerate(data["state_names"])}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("episode", help="ep_* folder with data.npz")
    ap.add_argument("--headless", action="store_true")
    args = ap.parse_args()

    from teleop.sim import SimRobot  # here, so tests import this module without MuJoCo

    data = load(args.episode)
    robot = SimRobot(headless=args.headless)
    try:
        got = replay(robot, data)
    finally:
        robot.stop()
    print("replay diagnostics (|replayed - recorded| position, m for lift/arm, rad otherwise)")
    print("  open-loop replay: this does not reproduce the original simulator state or physics clock")
    for j, (mx, mean) in diagnostics(data, got).items():
        print(f"  {j:12} max {mx:.4f}  mean {mean:.4f}")


if __name__ == "__main__":
    main()
