"""Command-to-motion latency: time from sending a lift step until the lift measurably moves.

  uv run python -m teleop.bench                  # MuJoCo, headless
  python3 -m teleop.bench --robot real           # on the robot (Web Teleop stopped, robot homed)

This is the robot leg only (send -> motion). The Quest -> laptop leg is not in this number.
"""

import argparse
import statistics
import time

from teleop.run import make_robot
from teleop.state import Command

STEP = 0.05  # m, alternating up/down from wherever the lift is
MOVED = 0.002  # m of measured travel that counts as "it moved"
TRIALS = 10


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", choices=["sim", "real"], default="sim")
    args = ap.parse_args()
    robot = make_robot(args.robot, headless=True)
    time.sleep(2.0)  # let the sim (or the status thread) settle before the first step
    lat = []
    try:
        for i in range(TRIALS):
            start = robot.positions()["lift"]
            t0 = time.monotonic()
            robot.send(Command({"lift": start + (STEP if i % 2 == 0 else -STEP)}))
            while abs(robot.positions()["lift"] - start) < MOVED:
                if time.monotonic() - t0 > 2.0:
                    raise SystemExit(f"trial {i}: lift never moved {MOVED * 1000:.0f} mm")
                time.sleep(0.001)
            lat.append(time.monotonic() - t0)
            time.sleep(1.0)
    finally:
        robot.stop()
    ms = sorted(x * 1000 for x in lat)
    print(f"{args.robot}: lift step latency over {TRIALS} trials: median {statistics.median(ms):.0f} ms,"
          f" min {ms[0]:.0f}, max {ms[-1]:.0f}")


if __name__ == "__main__":
    main()
