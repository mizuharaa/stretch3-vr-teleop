"""Main loop: read controller, map to a command, send to the robot, up to 30 times a second.

  uv run python -m teleop.run                  # keyboard stand-in + MuJoCo viewer
  uv run python -m teleop.run --record         # same, plus cameras and demo recording (X / Y)
  uv run python -m teleop.run --input quest    # real Quest 3 through XRoboToolkit
  python3 -m teleop.run --input quest --robot real --record   # on the robot, through stretch_body

Buttons follow the G1 PICO layout: the session starts PAUSED and A pauses/resumes; X starts a
recording and X again saves it, Y throws it away; toggles ignore re-presses within 0.25 s.
"""

import argparse
import time

from teleop.joystick import base_velocity, engaged, gripper_target, joystick_targets, tapped
from teleop.pose import pose_targets
from teleop.record import Recorder, action_row, state_row
from teleop.state import MAX_LEAD, Command, near

RATE_HZ = 30
TRIGGER_MOVED = 0.05  # after engaging, the trigger must move this much before it drives the gripper


def make_robot(kind: str, headless: bool, cameras: bool = False, model=None):
    """Sim or real backend; both offer positions(), send(Command), images() and stop()."""
    if kind == "real":
        from teleop.robot import RealRobot

        return RealRobot(cameras=cameras)
    from teleop.sim import SimRobot

    return SimRobot(headless=headless, cameras=cameras, model=model)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", choices=["keyboard", "quest"], default="keyboard")
    ap.add_argument("--robot", choices=["sim", "real"], default="sim")
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--record", metavar="DIR", nargs="?", const="episodes", help="enable X/Y demo recording")
    ap.add_argument("--room", choices=["fetch", "deliver", "floor"], help="sim only: the hospital room (teleop/room.py)")
    args = ap.parse_args()
    if args.room and args.robot == "real":
        ap.error("--room is a sim scene; it needs --robot sim")

    if args.input == "quest":
        from teleop.quest import Quest

        src = Quest()
    else:
        from teleop import keyboard

        src = keyboard.Keyboard()
        print(keyboard.__doc__)

    model = None
    if args.room:
        from teleop.room import TASKS, build

        model = build(args.room)
        print(f"room task {args.room}: {TASKS[args.room].instruction}")
    robot = make_robot(args.robot, args.headless, cameras=bool(args.record), model=model)
    rec = Recorder(args.record, RATE_HZ) if args.record else None
    paused, mode, wrist_mode, on = True, "joystick", False, False
    taps: dict[str, float] = {}
    last: dict[str, float] = {}
    anchor = None
    trigger0, gripper_live = 0.0, False
    prev = src.read(0.0)
    ticks, t_report = 0, time.monotonic()
    period = 1.0 / RATE_HZ
    t_prev = time.monotonic()
    print("PAUSED: press A to start")
    try:
        while not src.quit:
            t0 = time.monotonic()
            dt = min(t0 - t_prev, 0.1)  # real elapsed time, so speeds hold when the loop runs slow
            t_prev = t0
            c = src.read(dt)
            now = robot.positions()

            if tapped("a", c, prev, t0, taps):
                paused = not paused
                print("PAUSED" if paused else "running")
            if tapped("right_stick_click", c, prev, t0, taps):
                mode = "pose" if mode == "joystick" else "joystick"
                on = False  # re-anchor on the next tick if the grip is still held
                print(f"mode: {mode}")
            if tapped("b", c, prev, t0, taps):
                wrist_mode = not wrist_mode
                print(f"right stick drives: {'wrist' if wrist_mode else 'lift/arm'}")
            if tapped("x", c, prev, t0, taps):
                if rec is None:
                    print("recording is off: start with --record")
                elif rec.on:
                    print(f"saved {rec.save()}")
                else:
                    rec.start()
                    print(f"recording {rec.dir}")
            if tapped("y", c, prev, t0, taps) and rec is not None and rec.on:
                rec.discard()
                print("recording discarded")

            was_on, on = on, engaged(c, on) and not paused
            if on and not was_on:  # grip just pressed: start from where the robot really is
                last = dict(now)
                anchor = (c.right_pos, c.right_quat, dict(now))
                trigger0, gripper_live = c.right_trigger, False
            if was_on and not on:  # grip released or paused: freeze the arm joints; the gripper keeps its squeeze
                last = {j: now[j] for j in MAX_LEAD}
                robot.send(Command(dict(last)))

            targets: dict[str, float] = {}
            base = (0.0, 0.0)
            if on:
                base = base_velocity(c)
                if mode == "joystick":
                    targets = joystick_targets(c, prev, last, now, dt, wrist_mode)
                else:
                    targets = pose_targets(c.right_pos, c.right_quat, *anchor)
                targets = near(targets, now)
                gripper_live |= abs(c.right_trigger - trigger0) > TRIGGER_MOVED
                if gripper_live:
                    targets["gripper"] = gripper_target(c)
                last.update(targets)
            robot.send(Command(targets, *base))
            if rec is not None and rec.on:
                rec.add(t0, state_row(now), action_row(last, now, base), robot.images())
            prev = c

            ticks += 1
            if time.monotonic() - t_report >= 2.0:
                print(
                    f"{ticks / (time.monotonic() - t_report):4.1f} Hz | {'PAUSED' if paused else mode:8}"
                    f" | grip {'ON ' if on else 'off'}{' | REC' if rec is not None and rec.on else ''}"
                    f" | lift {now['lift']:.3f} target {last.get('lift', float('nan')):.3f}"
                    f" | arm {now['arm']:.3f} target {last.get('arm', float('nan')):.3f}"
                )
                ticks, t_report = 0, time.monotonic()
            time.sleep(max(0.0, period - (time.monotonic() - t0)))
    except KeyboardInterrupt:
        pass
    finally:
        try:
            if rec is not None and rec.on:
                print(f"saved unfinished episode {rec.save()}")  # never lose a demo to Ctrl-C
        finally:
            try:
                robot.stop()
            finally:
                src.close()


if __name__ == "__main__":
    main()
