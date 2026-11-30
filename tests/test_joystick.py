import pytest

from teleop.joystick import (
    ARM_SPEED,
    BASE_V_MAX,
    DEADZONE,
    DEBOUNCE_S,
    LIFT_SPEED,
    WRIST_SPEED,
    base_velocity,
    engaged,
    gripper_target,
    joystick_targets,
    tapped,
)
from teleop.state import LIMITS, MAX_LEAD, Controller, near

HOME = {"lift": 0.5, "arm": 0.1, "wrist_yaw": 0.0, "wrist_pitch": 0.0, "gripper": 0.0}
DT = 0.1
IDLE = Controller()


def test_deadman_has_hysteresis():
    half = Controller(right_grip=0.5)
    assert not engaged(half, was_on=False)  # not enough to engage
    assert engaged(half, was_on=True)  # but enough to stay engaged
    assert not engaged(Controller(right_grip=0.3), was_on=True)
    assert engaged(Controller(right_grip=0.7), was_on=False)


def test_stick_inside_deadzone_is_ignored():
    c = Controller(left_stick=(DEADZONE * 0.9, DEADZONE * 0.9), right_stick=(DEADZONE * 0.9, 0))
    assert base_velocity(c) == (0.0, 0.0)
    assert joystick_targets(c, IDLE, HOME, HOME, DT, wrist_mode=False)["arm"] == HOME["arm"]


def test_full_right_stick_moves_lift_and_arm_at_their_speeds():
    t = joystick_targets(Controller(right_stick=(1, 1)), IDLE, HOME, HOME, DT, wrist_mode=False)
    assert t["lift"] == pytest.approx(HOME["lift"] + LIFT_SPEED * DT)
    assert t["arm"] == pytest.approx(HOME["arm"] + ARM_SPEED * DT)
    assert "wrist_yaw" not in t


def test_wrist_mode_moves_wrist_not_lift():
    t = joystick_targets(Controller(right_stick=(1, 1)), IDLE, HOME, HOME, DT, wrist_mode=True)
    assert "lift" not in t and "arm" not in t
    assert t["wrist_yaw"] == pytest.approx(HOME["wrist_yaw"] - WRIST_SPEED * DT)  # stick right = yaw right
    assert t["wrist_pitch"] == pytest.approx(HOME["wrist_pitch"] + WRIST_SPEED * DT)


def test_targets_never_pass_joint_limits():
    top = {**HOME, "lift": LIMITS["lift"][1]}
    assert joystick_targets(Controller(right_stick=(0, 1)), IDLE, top, top, DT, False)["lift"] == LIMITS["lift"][1]


def test_targets_never_lead_the_joint_by_more_than_max_lead():
    now = {"lift": 0.5, "arm": 0.1}
    t = near({"lift": 0.9, "arm": -0.2, "gripper": 0.3}, now)
    assert t["lift"] == pytest.approx(0.5 + MAX_LEAD["lift"])
    assert t["arm"] == pytest.approx(0.1 - MAX_LEAD["arm"])
    assert t["gripper"] == 0.3  # gripper follows the trigger, not lead-limited


def test_trigger_sets_gripper_from_open_to_closed():
    assert gripper_target(Controller(right_trigger=0.0)) == pytest.approx(LIMITS["gripper"][1])
    assert gripper_target(Controller(right_trigger=1.0)) == pytest.approx(LIMITS["gripper"][0])


def test_left_stick_drives_and_turns_base():
    v, w = base_velocity(Controller(left_stick=(-1, 1)))  # forward + stick left
    assert v == pytest.approx(BASE_V_MAX)
    assert w > 0  # stick left = turn left


def test_button_tap_fires_once_per_press_and_debounces():
    taps = {}
    assert tapped("a", Controller(a=True), IDLE, 0.0, taps)
    assert not tapped("a", Controller(a=True), Controller(a=True), 0.05, taps)  # still held
    assert not tapped("a", Controller(a=True), IDLE, 0.1, taps)  # bounce re-press inside 0.25 s
    assert tapped("a", Controller(a=True), IDLE, 0.1 + DEBOUNCE_S, taps)
    assert tapped("x", Controller(x=True), IDLE, 0.11, taps)  # each button debounces on its own


def test_releasing_the_stick_stops_the_joint_where_it_is():
    ahead = {**HOME, "lift": 0.58}  # target ran 8 cm ahead of the measured lift
    was_pushing = Controller(right_stick=(0, 1))
    t = joystick_targets(IDLE, was_pushing, ahead, HOME, DT, wrist_mode=False)
    assert t["lift"] == pytest.approx(HOME["lift"])  # snapped to measured, no coast
    assert joystick_targets(IDLE, IDLE, ahead, HOME, DT, False)["lift"] == pytest.approx(0.58)  # then held
