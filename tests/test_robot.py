"""RealRobot against a fake stretch_body: checks call routing, units and the send-on-change rules, not hardware."""

import sys
import types

import pytest

from teleop.state import LIMITS, Command

PCT_OPEN = 177.6  # SE3 SG3 nominal pct_max_open, computed by the stretch_body review


class FakeJoint:
    def __init__(self, pos=0.0):
        self.status = {"pos": pos}
        self.motor = types.SimpleNamespace(status={"guarded_event": 0})
        self.moves = []

    def move_to(self, *a):
        self.moves.append(a)


class FakeRobot:
    def __init__(self):
        self.lift, self.arm, self.base, self.end_of_arm = FakeJoint(0.5), FakeJoint(0.1), FakeJoint(), FakeJoint()
        self.end_of_arm.status = {
            "wrist_yaw": {"pos": 0.2},
            "wrist_pitch": {"pos": -0.1},
            "stretch_gripper": {"pos_pct": PCT_OPEN},
        }
        self.end_of_arm.get_joint = lambda name: types.SimpleNamespace(pct_max_open=PCT_OPEN)
        self.base.set_velocity = lambda v, w: self.base.moves.append((v, w))
        self.pushes = 0

    def startup(self):
        return True

    def is_homed(self):
        return True

    def push_command(self):
        self.pushes += 1

    def stop(self):
        pass


@pytest.fixture
def robot(monkeypatch):
    sb = types.ModuleType("stretch_body")
    sb.robot = types.SimpleNamespace(Robot=FakeRobot)
    monkeypatch.setitem(sys.modules, "stretch_body", sb)
    monkeypatch.setitem(sys.modules, "stretch_body.robot", sb.robot)
    monkeypatch.delitem(sys.modules, "teleop.robot", raising=False)
    from teleop.robot import RealRobot

    return RealRobot()


def test_gripper_units_map_closed_to_minus_100_and_open_to_pct_max_open(robot):
    from teleop.robot import from_pct, to_pct

    assert to_pct(LIMITS["gripper"][1], PCT_OPEN) == pytest.approx(PCT_OPEN)
    assert to_pct(LIMITS["gripper"][0], PCT_OPEN) == pytest.approx(-100)
    assert from_pct(to_pct(0.1, PCT_OPEN), PCT_OPEN) == pytest.approx(0.1)
    assert robot.positions()["gripper"] == pytest.approx(LIMITS["gripper"][1])


def test_send_routes_each_joint_and_pushes_once(robot):
    robot.send(Command({"lift": 0.6, "arm": 0.2, "wrist_yaw": 0.3, "gripper": LIMITS["gripper"][0]}, 0.1, 0.2))
    r = robot.r
    assert r.lift.moves == [(0.6,)] and r.arm.moves == [(0.2,)]
    assert r.end_of_arm.moves == [("wrist_yaw", 0.3), ("stretch_gripper", pytest.approx(-100))]
    assert r.base.moves == [(0.1, 0.2)]
    assert r.pushes == 1


def test_unchanged_targets_are_not_resent(robot):
    robot.send(Command({"lift": 0.6, "gripper": LIMITS["gripper"][0]}))
    robot.send(Command({"lift": 0.6, "gripper": LIMITS["gripper"][0]}))  # same squeeze held
    assert len(robot.r.lift.moves) == 1 and len(robot.r.end_of_arm.moves) == 1
    robot.send(Command({"lift": 0.61}))
    assert len(robot.r.lift.moves) == 2


def test_contact_holds_the_joint_until_a_tick_without_it(robot):
    robot.send(Command({"lift": 0.6}))
    robot.r.lift.motor.status["guarded_event"] = 1  # firmware tripped a contact stop
    robot.send(Command({"lift": 0.65}))
    robot.send(Command({"lift": 0.7}))
    assert robot.r.lift.moves == [(0.6,)]  # did not push again into the contact
    robot.send(Command())  # grip released
    robot.send(Command({"lift": 0.7}))
    assert robot.r.lift.moves[-1] == (0.7,)
