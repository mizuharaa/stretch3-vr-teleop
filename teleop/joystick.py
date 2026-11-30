"""Joystick mode: sticks drive joint speeds, the trigger sets the gripper, the grip is a deadman.

Layout follows Hello Robot's stretch_mujoco gamepad example and the G1 PICO joystick block:
left stick = base drive/turn, right stick = arm (x) and lift (y), B swaps the right stick to wrist
yaw (x) and pitch (y), trigger squeeze = gripper close. run.py only calls these while the grip is held.

Targets are integrated from the last *commanded* target, not the measured position, so the
setpoint leads the joint at the chosen speed; run.py caps that lead with state.near().
"""

import math

from teleop.state import LIMITS, Controller, clamp

# Tuning knobs: sim-safe starting values, re-tune on the real robot.
GRIP_ON, GRIP_OFF = 0.6, 0.4  # deadman hysteresis, so a half-squeezed grip doesn't flicker
DEADZONE = 0.12  # g1-pico-teleop stick_deadzone
DEBOUNCE_S = 0.25  # g1-pico-teleop pause_debounce_s / arms_debounce_s
BASE_V_MAX = 0.3  # m/s, Hello's gamepad example cap
BASE_W_MAX = 1.0  # rad/s
LIFT_SPEED = 0.15  # m/s at full stick
ARM_SPEED = 0.15  # m/s
WRIST_SPEED = 1.0  # rad/s


def deadzone(v: float) -> float:
    """Zero inside the deadzone, then rescale so the output still reaches +-1 with no jump at the edge."""
    if abs(v) <= DEADZONE:
        return 0.0
    return math.copysign((abs(v) - DEADZONE) / (1 - DEADZONE), v)


def tapped(name: str, c: Controller, prev: Controller, t: float, taps: dict[str, float]) -> bool:
    """True once per press of button `name`; a re-press within DEBOUNCE_S of the last tap is ignored.
    taps maps button name -> time of its last accepted tap, and is updated here."""
    if not getattr(c, name) or getattr(prev, name) or t - taps.get(name, -math.inf) < DEBOUNCE_S:
        return False
    taps[name] = t
    return True


def engaged(c: Controller, was_on: bool) -> bool:
    return c.right_grip >= (GRIP_OFF if was_on else GRIP_ON)


def base_velocity(c: Controller) -> tuple[float, float]:
    """(linear m/s, angular rad/s) from the left stick. Stick left turns left."""
    x, y = (deadzone(a) for a in c.left_stick)
    return y * BASE_V_MAX, -x * BASE_W_MAX


def gripper_target(c: Controller) -> float:
    """Trigger released = fully open, fully squeezed = fully closed."""
    open_, closed = LIMITS["gripper"][1], LIMITS["gripper"][0]
    return open_ + c.right_trigger * (closed - open_)


def joystick_targets(
    c: Controller,
    prev: Controller,
    last: dict[str, float],
    now: dict[str, float],
    dt: float,
    wrist_mode: bool,
) -> dict[str, float]:
    """New lift/arm (or wrist) targets for one tick.

    last: targets commanded on the previous tick (seeded from measured positions on engage).
    now: measured positions. When a stick axis returns to centre, that joint's target snaps once to
    its measured position, so it stops where it is instead of coasting to a target that ran ahead.
    """
    # joint -> (right-stick axis index, speed at full stick); stick right = wrist yaw right (negative)
    axes = (
        {"wrist_yaw": (0, -WRIST_SPEED), "wrist_pitch": (1, WRIST_SPEED)}
        if wrist_mode
        else {"arm": (0, ARM_SPEED), "lift": (1, LIFT_SPEED)}
    )
    t = {}
    for joint, (i, speed) in axes.items():
        v = deadzone(c.right_stick[i])
        if v:
            t[joint] = last[joint] + v * speed * dt
        elif deadzone(prev.right_stick[i]):
            t[joint] = now[joint]
        else:
            t[joint] = last[joint]
    return clamp(t)
