"""The two data types every stage passes around: one controller frame in, one robot command out."""

from dataclasses import dataclass, field


@dataclass
class Controller:
    """One frame of Quest input.

    Sticks are (x, y) in [-1, 1], with +x right and +y forward/up. Trigger and grip are in [0, 1].
    right_pos is the right controller position in metres in the headset's tracking frame, which
    XRoboToolkit reports OpenXR-style: x right, y up, z toward the operator. right_quat is (x, y, z, w).
    Verify both conventions on the real headset before trusting pose mode.
    """

    left_stick: tuple[float, float] = (0.0, 0.0)
    right_stick: tuple[float, float] = (0.0, 0.0)
    right_trigger: float = 0.0
    right_grip: float = 0.0
    a: bool = False  # pause / resume (G1 PICO layout)
    b: bool = False
    x: bool = False  # start recording, press again to save
    y: bool = False  # discard the recording
    right_stick_click: bool = False
    right_pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
    right_quat: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)


@dataclass
class Command:
    """Absolute position targets for the joints that should move, plus base velocity."""

    targets: dict[str, float] = field(default_factory=dict)
    base_v: float = 0.0  # m/s, + = forward
    base_w: float = 0.0  # rad/s, + = turn left


# Joint ranges shared by sim and robot. Lift/wrist from the sim's MJCF; arm is 4 telescoping links of
# 0.13 m; gripper uses Stretch's command range (-0.376 closed .. 0.56 open), which the sim also accepts.
# Wrist ranges narrowed to what SE3 stretch_body allows (yaw >= -1.345, pitch <= 0.451); it clips anyway.
LIMITS: dict[str, tuple[float, float]] = {
    "lift": (0.0, 1.1),
    "arm": (0.0, 0.52),
    "wrist_yaw": (-1.34, 4.42),
    "wrist_pitch": (-1.57, 0.45),
    "gripper": (-0.376, 0.56),
}

# How far a target may run ahead of the measured joint (m for lift/arm, rad for wrist). A guard against
# tracking glitches and runaway targets; too tight and the sim's position servos crawl (3 cm gave 0.014 m/s).
# These four are also the joints frozen when the grip is released. The gripper follows the trigger instead.
MAX_LEAD = {"lift": 0.1, "arm": 0.1, "wrist_yaw": 0.5, "wrist_pitch": 0.5}


def clamp(targets: dict[str, float]) -> dict[str, float]:
    """Clip every target into its joint range, so no mapping can command past a hard stop."""
    return {j: min(max(v, LIMITS[j][0]), LIMITS[j][1]) for j, v in targets.items()}


def near(targets: dict[str, float], now: dict[str, float]) -> dict[str, float]:
    """Keep each arm-joint target within MAX_LEAD of the measured position."""
    return {
        j: min(max(v, now[j] - MAX_LEAD[j]), now[j] + MAX_LEAD[j]) if j in MAX_LEAD else v
        for j, v in targets.items()
    }
