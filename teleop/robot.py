"""Real Stretch 3 backend through stretch_body, Hello Robot's Python driver (no ROS 2 involved).

Run on the robot, with nothing else holding the motors: stop Web Teleop (`pm2 stop all`) and any
stretch_driver first. The robot must already be homed (`stretch_robot_home.py`).
Untested on hardware as of 2026-11-21; API checked against stretch_body 92c9db0.

Two firmware behaviours shape send():
- Every new lift/arm command clears a contact (guarded) stop, and a stop needs 50 ms of high effort
  to trip. Re-sending every 33 ms tick would keep pushing into whatever it hit. So targets go out
  only when they change, and a joint that reports a contact is held until a command arrives
  without it (run.py sends none once the grip is released).
- The gripper and wrist servos back off a little when they stall, to avoid overheating. Re-sending
  the same squeeze every tick would undo that, so they also send only on change.
"""

import signal

import stretch_body.robot

from teleop.state import LIMITS, Command

G_CLOSED, G_OPEN = LIMITS["gripper"]  # our units (the sim's); stretch_body uses percent
PCT_CLOSED = -100.0  # stretch_body: -100 closed, 0 fingertips touching, pct_max_open fully open
RESEND = {"lift": 0.001, "arm": 0.001, "wrist_yaw": 0.01, "wrist_pitch": 0.01, "gripper": 0.01}
GUARDED = ("lift", "arm")


def to_pct(g: float, pct_open: float) -> float:
    return PCT_CLOSED + (pct_open - PCT_CLOSED) * (g - G_CLOSED) / (G_OPEN - G_CLOSED)


def from_pct(p: float, pct_open: float) -> float:
    return G_CLOSED + (G_OPEN - G_CLOSED) * (p - PCT_CLOSED) / (pct_open - PCT_CLOSED)


class RealRobot:
    def __init__(self, cameras: bool = False) -> None:
        self.cams = None
        self.r = stretch_body.robot.Robot()
        ok = self.r.startup()
        # startup() swaps Ctrl-C for its own exception; restore the normal one so run.py's
        # KeyboardInterrupt handling and finally/stop() behave the same as in the sim.
        signal.signal(signal.SIGINT, signal.default_int_handler)
        if not ok or not self.r.is_homed():
            try:
                self.r.stop()  # a partial startup still holds the lock and runs status threads
            finally:
                raise SystemExit(
                    "robot is not homed: run stretch_robot_home.py first"
                    if ok
                    else "stretch_body could not start: stop Web Teleop (pm2 stop all) and stretch_driver"
                )
        self.pct_open = self.r.end_of_arm.get_joint("stretch_gripper").pct_max_open
        self.sent: dict[str, float] = {}
        self.blocked: set[str] = set()
        self.contacts = {j: self._contacts(j) for j in GUARDED}
        if cameras:
            from teleop.cameras import RealSense

            try:
                self.cams = RealSense()
            except BaseException:
                self.r.stop()
                raise

    def images(self) -> dict:
        """BGR uint8 frames by camera name; empty when cameras are off."""
        return self.cams.images() if self.cams else {}

    def _contacts(self, joint: str) -> int:
        return getattr(self.r, joint).motor.status["guarded_event"]

    def positions(self) -> dict[str, float]:
        eoa = self.r.end_of_arm.status
        return {
            "lift": self.r.lift.status["pos"],
            "arm": self.r.arm.status["pos"],
            "wrist_yaw": eoa["wrist_yaw"]["pos"],
            "wrist_pitch": eoa["wrist_pitch"]["pos"],
            "gripper": from_pct(eoa["stretch_gripper"]["pos_pct"], self.pct_open),
        }

    def send(self, cmd: Command) -> None:
        self.blocked &= set(cmd.targets)  # a tick without the joint (grip released) lifts the hold
        for j in GUARDED:
            n = self._contacts(j)
            if n != self.contacts[j]:
                self.contacts[j] = n
                self.blocked.add(j)
                print(f"{j}: contact detected, holding it until the grip is released")
        for joint, x in cmd.targets.items():
            if joint in self.blocked or abs(x - self.sent.get(joint, float("inf"))) < RESEND[joint]:
                continue
            self.sent[joint] = x
            if joint in GUARDED:
                getattr(self.r, joint).move_to(x)  # queued until push_command
            elif joint == "gripper":
                self.r.end_of_arm.move_to("stretch_gripper", to_pct(x, self.pct_open))
            else:
                self.r.end_of_arm.move_to(joint, x)  # Dynamixel joints move immediately
        self.r.base.set_velocity(cmd.base_v, cmd.base_w)
        self.r.push_command()

    def stop(self) -> None:
        try:
            self.r.base.set_velocity(0.0, 0.0)
            self.r.push_command()
            self.r.stop()
        finally:
            if self.cams:
                self.cams.stop()
