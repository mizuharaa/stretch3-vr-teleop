"""Check the Quest conventions quest.py and pose.py assume, before any robot is connected.

    python -m teleop.probe        (XRoboToolkit service running, headset app connected)

Prints 5 lines a second. Hold the right grip, then do each move below and read the "robot" columns:
what pose mode would command, relative to where you pressed the grip. Every sign should match.
"""

import time

import xrobotoolkit_sdk as xrt

from teleop.joystick import engaged
from teleop.pose import pose_targets
from teleop.quest import Quest

CHECKS = """\
Hold the right grip, then:
  1. hand UP 10 cm             -> lift  about +0.10
  2. hand FORWARD 10 cm        -> arm   about +0.10   (away from you)
  3. twist hand RIGHT (cw from above) -> yaw negative  (same way as right stick in wrist mode)
  4. left stick forward / right  -> L (+0, +1) / (+1, +0)
  5. press A, B, X, Y, right stick click -> each shows up once
  6. age stays small while tracking; quit the headset app -> age climbs, grip forced 0.00 past 200 ms
Ctrl-C to quit.
"""
MID = {"lift": 0.5, "arm": 0.26, "wrist_yaw": 0.0}  # mid-range, so clamping hides no sign


def main() -> None:
    print(CHECKS)
    q = Quest()
    on, anchor = False, None
    stamp, fresh = None, time.monotonic()
    try:
        while True:
            for _ in range(20):  # poll every ~10 ms for a new headset frame, print every ~0.2 s
                s = xrt.get_time_stamp_ns()
                if s != stamp:
                    stamp, fresh = s, time.monotonic()
                c = q.read(0.01)  # as often as run.py does, so quest.py's stale check sees what it would
                time.sleep(0.01)
            age_ms = (time.monotonic() - fresh) * 1000  # quest.STALE_S forces the grip off past 200
            was_on, on = on, engaged(c, on)
            if on and not was_on:
                anchor = (c.right_pos, c.right_quat)
            qn = sum(v * v for v in c.right_quat) ** 0.5  # ~1.00 if the pose really is [x y z qx qy qz qw]
            line = (
                f"age {age_ms:4.0f} ms | grip {c.right_grip:.2f} trig {c.right_trigger:.2f}"
                f" | L ({c.left_stick[0]:+.2f},{c.left_stick[1]:+.2f}) R ({c.right_stick[0]:+.2f},{c.right_stick[1]:+.2f})"
                f" | {''.join(k for k in 'abxy' if getattr(c, k))}{'click' if c.right_stick_click else ''}"
                f" | pos ({c.right_pos[0]:+.3f},{c.right_pos[1]:+.3f},{c.right_pos[2]:+.3f}) |q| {qn:.2f}"
            )
            if on:
                t = pose_targets(c.right_pos, c.right_quat, *anchor, MID)
                line += " | robot " + " ".join(f"{j} {t[j] - MID[j]:+.2f}" for j in ("lift", "arm", "wrist_yaw"))
            print(line)
    except KeyboardInterrupt:
        pass
    finally:
        q.close()


if __name__ == "__main__":
    main()
