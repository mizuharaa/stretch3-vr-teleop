import numpy as np
import pytest

from teleop.record import ACTION_NAMES, STATE_NAMES
from teleop.state import Command
from tools.replay import commands, diagnostics, replay, settle

T0 = 98765.4321  # time.monotonic() values are large


def data(t):
    n = len(t)
    action = np.arange(n * 7, dtype=np.float32).reshape(n, 7)
    return dict(t=np.asarray(t), state=np.zeros((n, 5), np.float32), action=action,
                state_names=STATE_NAMES, action_names=ACTION_NAMES)


def test_commands_map_rows_by_name_from_zero():
    out = list(commands(data([T0, T0 + 0.04])))
    assert [round(dt, 9) for dt, _ in out] == [0.0, 0.04]
    assert out[1][1] == Command(dict(zip(STATE_NAMES, [7.0, 8.0, 9.0, 10.0, 11.0])), 12.0, 13.0)


class Fake:
    """Fake clock and robot: sleep advances the clock; every call is logged with its time."""

    def __init__(self, offset=0.0):
        self.now, self.log, self.offset = 50.0, [], offset

    def clock(self):
        return self.now

    def sleep(self, s):
        self.now += s

    def positions(self):
        self.log.append(("read", self.now))
        return {j: self.offset for j in STATE_NAMES}

    def send(self, cmd):
        self.log.append(("send", self.now, cmd))


def test_sends_in_order_at_absolute_deadlines_reading_first():
    d = data([T0, T0 + 0.03, T0 + 0.10, T0 + 0.11])
    fake = Fake()
    replay(fake, d, clock=fake.clock, sleep=fake.sleep)
    assert [e[0] for e in fake.log] == ["read", "send"] * 4
    sends = [e for e in fake.log if e[0] == "send"]
    assert [s[1] - 50.0 for s in sends] == pytest.approx([0.0, 0.03, 0.10, 0.11], abs=1e-9)
    assert [s[2] for s in sends] == [c for _, c in commands(d)]


def test_late_ticks_do_not_accumulate():
    fake = Fake()
    slow_send = fake.send

    def send(cmd):  # every send costs 0.05 s, longer than the 0.03 s spacing
        slow_send(cmd)
        fake.now += 0.05

    fake.send = send
    replay(fake, data([T0 + 0.03 * i for i in range(4)]), clock=fake.clock, sleep=fake.sleep)
    sends = [e[1] - 50.0 for e in fake.log if e[0] == "send"]
    assert sends == pytest.approx([0.0, 0.05, 0.10, 0.15])  # runs late but never sleeps after a missed deadline


def test_diagnostics_report_a_known_offset():
    d = data([T0, T0 + 0.03, T0 + 0.06])
    d["state"][:, 0] = [0.0, 0.1, 0.2]  # lift recorded 0, 0.1, 0.2; replay reads 0.25 throughout
    fake = Fake(offset=0.25)
    got = replay(fake, d, clock=fake.clock, sleep=fake.sleep)
    stats = diagnostics(d, got)
    assert stats["lift"] == pytest.approx((0.25, 0.15))  # (max, mean) absolute difference
    assert stats["arm"] == pytest.approx((0.25, 0.25))


class Servo(Fake):
    """Fake robot that ignores its first send (the sim's startup home keyframe overwrites it), then moves
    each joint 0.1 per send toward the target; joints in `stuck` never move."""

    def __init__(self, stuck=()):
        super().__init__()
        self.pos, self.stuck, self.sends = {j: 0.0 for j in STATE_NAMES}, stuck, []

    def positions(self):
        return dict(self.pos)

    def send(self, cmd):
        self.sends.append(cmd)
        if len(self.sends) == 1:
            return
        for j, v in cmd.targets.items():
            if j not in self.stuck:
                self.pos[j] += max(-0.1, min(0.1, v - self.pos[j]))


def test_settle_drives_to_the_first_recorded_state_with_the_base_still():
    d = data([T0, T0 + 0.03])
    d["state"][0] = [0.3, 0.05, 0.0, -0.1, 0.0]
    d["action"][0, 5:] = [0.2, 0.3]  # a moving base in the first action row must not leak into settle
    robot = Servo()
    settle(robot, d, clock=robot.clock, sleep=robot.sleep)
    assert robot.pos == pytest.approx(dict(zip(STATE_NAMES, d["state"][0])), abs=1e-6)
    assert len(robot.sends) == 4  # the ignored first send is repeated until the 0.3 m lift arrives
    assert all(c == Command(dict(zip(STATE_NAMES, map(float, d["state"][0])))) for c in robot.sends)


def test_settle_times_out_naming_the_joint_that_did_not_arrive():
    d = data([T0, T0 + 0.03])
    d["state"][0, 0] = 0.3
    robot = Servo(stuck=("lift",))
    with pytest.raises(RuntimeError, match="lift"):
        settle(robot, d, clock=robot.clock, sleep=robot.sleep, timeout=1.0)
