"""Defines "done" for pose mode: the invariants teleop.pose.pose_targets must keep."""

import math

import pytest

from teleop.pose import ARM_GAIN, LIFT_GAIN, YAW_GAIN, pose_targets
from teleop.state import LIMITS

ANCHOR_JOINTS = {"lift": 0.5, "arm": 0.2, "wrist_yaw": 0.0}
P0 = (0.1, 1.2, -0.3)  # anywhere in the room; only the change from here matters
Q0 = (0.0, 0.0, 0.0, 1.0)


def yaw_quat(theta):
    """Rotation of theta radians about vertical (+y in OpenXR)."""
    return (0.0, math.sin(theta / 2), 0.0, math.cos(theta / 2))


def moved(dx=0.0, dy=0.0, dz=0.0):
    return (P0[0] + dx, P0[1] + dy, P0[2] + dz)


def test_no_motion_no_jump():
    t = pose_targets(P0, Q0, P0, Q0, ANCHOR_JOINTS)
    for j in ANCHOR_JOINTS:
        assert t[j] == pytest.approx(ANCHOR_JOINTS[j])


def test_hand_up_raises_lift_only():
    t = pose_targets(moved(dy=0.1), Q0, P0, Q0, ANCHOR_JOINTS)
    assert t["lift"] == pytest.approx(0.5 + 0.1 * LIFT_GAIN)
    assert t["arm"] == pytest.approx(0.2)


def test_hand_forward_extends_arm_only():
    t = pose_targets(moved(dz=-0.1), Q0, P0, Q0, ANCHOR_JOINTS)  # forward is -z
    assert t["arm"] == pytest.approx(0.2 + 0.1 * ARM_GAIN)
    assert t["lift"] == pytest.approx(0.5)


def test_sideways_moves_nothing():
    t = pose_targets(moved(dx=0.2), Q0, P0, Q0, ANCHOR_JOINTS)
    for j in ANCHOR_JOINTS:
        assert t[j] == pytest.approx(ANCHOR_JOINTS[j])


def test_twist_left_turns_wrist_left():
    t = pose_targets(P0, yaw_quat(0.3), P0, Q0, ANCHOR_JOINTS)
    assert t["wrist_yaw"] == pytest.approx(0.3 * YAW_GAIN)


def test_twist_is_relative_to_anchor():
    t = pose_targets(P0, yaw_quat(1.3), P0, yaw_quat(1.0), ANCHOR_JOINTS)
    assert t["wrist_yaw"] == pytest.approx(0.3 * YAW_GAIN)


def test_never_past_limits():
    t = pose_targets(moved(dy=5.0, dz=-5.0), Q0, P0, Q0, ANCHOR_JOINTS)
    assert t["lift"] == LIMITS["lift"][1]
    assert t["arm"] == LIMITS["arm"][1]


def test_tilted_controller_twist_still_counts_about_vertical():
    from scipy.spatial.transform import Rotation as R

    tilt = R.from_euler("x", 0.4)  # controller pitched forward, held that way the whole stroke
    anchor_q = tuple(tilt.as_quat())  # scipy quats are (x, y, z, w), same as ours
    hand_q = tuple((R.from_euler("y", 0.3) * tilt).as_quat())  # then twisted 0.3 rad about world up
    t = pose_targets(P0, hand_q, P0, anchor_q, ANCHOR_JOINTS)
    assert t["wrist_yaw"] == pytest.approx(0.3 * YAW_GAIN)


def test_large_twist_keeps_its_sign():
    t = pose_targets(P0, yaw_quat(3.0), P0, Q0, ANCHOR_JOINTS)  # just under half a turn
    assert t["wrist_yaw"] == pytest.approx(min(3.0 * YAW_GAIN, LIMITS["wrist_yaw"][1]))


def test_wrist_yaw_never_past_limit():
    near_top = {**ANCHOR_JOINTS, "wrist_yaw": 4.3}
    t = pose_targets(P0, yaw_quat(0.5), P0, Q0, near_top)
    assert t["wrist_yaw"] == LIMITS["wrist_yaw"][1]
