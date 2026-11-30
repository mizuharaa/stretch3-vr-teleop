"""Pose ("gyro") mode: while the grip is held, the arm follows your hand like a clutch.

Why no IK solver: Stretch's joints are already Cartesian. The lift moves straight up, the arm
telescopes straight out, and the wrist yaws about vertical. So each hand axis maps to one joint.

Frames (assumed, verify on the headset Monday): positions are OpenXR, x right, y up, z toward
the operator, so "forward" is -z. Quaternions are (x, y, z, w). The operator stands facing the
direction the arm extends.
"""

import math

from scipy.spatial.transform import Rotation

from teleop.state import clamp

LIFT_GAIN = 1.0  # robot metres per hand metre, up/down
ARM_GAIN = 1.0  # robot metres per hand metre, forward/back
YAW_GAIN = 1.0  # wrist radians per hand radian of twist about vertical


def pose_targets(
    hand_pos: tuple[float, float, float],
    hand_quat: tuple[float, float, float, float],
    anchor_pos: tuple[float, float, float],
    anchor_quat: tuple[float, float, float, float],
    anchor_joints: dict[str, float],
) -> dict[str, float]:
    """Lift, arm and wrist_yaw targets from hand motion since the grip was pressed.

    Inputs:
        hand_pos, hand_quat: right controller pose now.
        anchor_pos, anchor_quat: right controller pose at the moment the grip was pressed.
        anchor_joints: measured joint positions at that same moment; needs "lift", "arm", "wrist_yaw".
    Output:
        {"lift": ..., "arm": ..., "wrist_yaw": ...} absolute targets, clamped to joint limits.

    Translation: up (+y) adds to the lift, forward (-z) adds to the arm, sideways (x) is ignored.
    Rotation: `rel` is the turn from the anchor pose to now, expressed in the world frame. Its twist
    about world +y (swing-twist decomposition) is the quaternion (0, y, 0, w) built from rel's own
    y and w, whose angle is 2*atan2(y, w). Unlike an Euler yaw, that stays right with the controller
    tilted. math.remainder wraps it into [-pi, pi]. run.py caps how far any target leads the joint.
    """
    dy = hand_pos[1] - anchor_pos[1]
    dz = hand_pos[2] - anchor_pos[2]
    rel = Rotation.from_quat(hand_quat) * Rotation.from_quat(anchor_quat).inv()
    _, y, _, w = rel.as_quat()
    twist = math.remainder(2 * math.atan2(y, w), 2 * math.pi)
    return clamp(
        {
            "lift": anchor_joints["lift"] + dy * LIFT_GAIN,
            "arm": anchor_joints["arm"] - dz * ARM_GAIN,
            "wrist_yaw": anchor_joints["wrist_yaw"] + twist * YAW_GAIN,
        }
    )
