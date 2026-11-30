"""teleop/policy.py: key mapping, the parked base, the real-robot gate and the hook wiring.

The xfail tests at the bottom define "done" for Daniel's two CORE functions, limit_action and stop_reason.
No lerobot, torch or grpc here; FakeBackend stands in for SimRobot/RealRobot.
"""

import math

import numpy as np
import pytest

from teleop import policy
from teleop.record import ACTION_NAMES, STATE_NAMES
from teleop.state import LIMITS, MAX_LEAD, Command, clamp

MID = {j: (lo + hi) / 2 for j, (lo, hi) in LIMITS.items()}
TODO = dict(strict=True, raises=NotImplementedError, reason="TODO(daniel)")


class FakeBackend:
    def __init__(self, now=MID):
        self.now, self.sent, self.stops = dict(now), [], 0

    def positions(self):
        return dict(self.now)

    def send(self, cmd):
        self.sent.append(cmd)

    def stop(self):
        self.stops += 1


def make_counter():
    made = []

    def make():
        made.append(FakeBackend())
        return made[-1]

    return make, made


def action(targets, base=(0.3, -0.7)):
    return {f"{j}.pos": v for j, v in targets.items()} | {"base_v": base[0], "base_w": base[1]}


@pytest.fixture
def hooks(monkeypatch):
    """Working stand-ins for the CORE stubs, recording what they were called with."""
    calls = {"stop": []}
    monkeypatch.setattr(policy, "limit_action", lambda targets, now, prev, dt: dict(targets))

    def stop_reason(now, targets, dt):
        calls["stop"].append((now, targets, dt))
        return calls.get("reason")

    monkeypatch.setattr(policy, "stop_reason", stop_reason)
    return calls


# --- keys and observation -------------------------------------------------------------------------


def test_action_keys_follow_the_training_order():
    assert [k.removesuffix(".pos") for k in policy.ACTION_KEYS] == ACTION_NAMES
    assert policy.OBS_KEYS == [f"{j}.pos" for j in STATE_NAMES]


def test_observation_flips_bgr_to_rgb_keeps_shape_and_renames_cameras():
    wrist = np.zeros((270, 480, 3), np.uint8)
    wrist[..., 0] = 255  # pure blue in BGR
    head = np.zeros((240, 424, 3), np.uint8)
    obs = policy.observation(MID, {"wrist": wrist, "head": head}, {"wrist": "camera1", "head": "camera2"})
    assert [k for k in obs if k.endswith(".pos")] == policy.OBS_KEYS
    assert obs["lift.pos"] == MID["lift"]
    assert set(obs) - set(policy.OBS_KEYS) == {"camera1", "camera2"}
    assert obs["camera1"].shape == (270, 480, 3) and obs["camera2"].shape == (240, 424, 3)
    assert (obs["camera1"][..., 2] == 255).all() and (obs["camera1"][..., 0] == 0).all()


def test_observation_without_rename_keeps_our_camera_names():
    obs = policy.observation(MID, {"wrist": np.zeros((2, 2, 3), np.uint8)})
    assert "wrist" in obs


# --- command: parked base and the clamp fallback --------------------------------------------------


@pytest.mark.parametrize("kind", ["sim", "fake", "real"])
def test_command_parks_the_base_whatever_the_policy_says(hooks, kind):
    cmd = policy.command(action(MID, base=(0.5, 1.0)), MID, None, None, kind)
    assert (cmd.base_v, cmd.base_w) == (0.0, 0.0)
    assert cmd.targets == MID


def test_command_refuses_real_while_limit_action_is_unwritten():
    with pytest.raises(NotImplementedError):
        policy.command(action(MID), MID, None, None, "real")


@pytest.mark.parametrize("kind", ["sim", "fake"])
def test_command_falls_back_to_clamp_off_the_real_robot(kind):
    wild = dict(MID, lift=5.0, arm=-1.0)
    with pytest.warns(UserWarning, match="limit_action"):
        cmd = policy.command(action(wild), MID, None, None, kind)
    assert cmd.targets == clamp(wild)
    assert (cmd.base_v, cmd.base_w) == (0.0, 0.0)


# --- the gate -------------------------------------------------------------------------------------


def test_gate_refuses_real_before_any_construction():
    make, made = make_counter()
    with pytest.raises(SystemExit, match="limit_action.*stop_reason"):
        policy.open_backend("real", make)
    assert made == []


def test_gate_builds_fake_without_the_hooks():
    make, made = make_counter()
    assert policy.open_backend("fake", make) is made[0]
    assert len(made) == 1


def test_gate_opens_real_once_both_hooks_work(hooks):
    make, made = make_counter()
    assert policy.open_backend("real", make) is made[0]
    assert len(made) == 1


def test_gate_names_only_the_hook_still_missing(monkeypatch):
    monkeypatch.setattr(policy, "limit_action", lambda targets, now, prev, dt: dict(targets))
    make, made = make_counter()
    with pytest.raises(SystemExit) as e:
        policy.open_backend("real", make)
    assert "stop_reason" in str(e.value) and "limit_action" not in str(e.value)
    assert made == []


# --- act: the hooks wired in the right place ------------------------------------------------------


def test_act_passes_now_targets_and_dt_to_stop_reason(hooks):
    b = FakeBackend()
    targets = dict(MID, lift=0.6)
    policy.act(b, "real", action(targets), None, 0.033)
    assert hooks["stop"] == [(MID, targets, 0.033)]


def test_act_stops_once_and_sends_nothing_on_a_reason(hooks):
    hooks["reason"] = "link silent"
    b = FakeBackend()
    with pytest.raises(SystemExit, match="policy stopped: link silent"):
        policy.act(b, "real", action(MID), None, 0.5)
    assert b.stops == 1 and b.sent == []


def test_act_sends_one_parked_command_without_a_reason(hooks):
    b = FakeBackend()
    sent = policy.act(b, "real", action(MID, base=(0.2, 0.5)), None, None)
    assert len(b.sent) == 1 and b.stops == 0
    assert isinstance(b.sent[0], Command) and (b.sent[0].base_v, b.sent[0].base_w) == (0.0, 0.0)
    assert sent == b.sent[0].targets == MID


def test_act_on_real_with_unwritten_stop_reason_raises_and_sends_nothing(monkeypatch):
    monkeypatch.setattr(policy, "limit_action", lambda targets, now, prev, dt: dict(targets))
    b = FakeBackend()
    with pytest.raises(NotImplementedError):
        policy.act(b, "real", action(MID), None, None)
    assert b.sent == [] and b.stops == 0


def test_act_off_the_real_robot_skips_unwritten_stop_reason_with_a_warning():
    b = FakeBackend()
    with pytest.warns(UserWarning, match="stop_reason"):
        policy.act(b, "sim", action(MID), None, None)
    assert len(b.sent) == 1


# --- park: stopping a sim that already shut itself down -------------------------------------------


class GoneBackend(FakeBackend):
    def __init__(self, error):
        super().__init__()
        self.error = error

    def stop(self):
        self.stops += 1
        raise self.error


@pytest.mark.parametrize("error", [ConnectionError("not running"), EOFError()])
def test_park_tolerates_a_sim_that_already_stopped_itself(error):
    b = GoneBackend(error)
    policy.park(b, "sim")
    assert b.stops == 1


@pytest.mark.parametrize("kind", ["real", "fake"])
def test_park_raises_the_same_error_off_the_sim(kind):
    with pytest.raises(ConnectionError):
        policy.park(GoneBackend(ConnectionError("not running")), kind)


def test_park_raises_other_sim_errors():
    with pytest.raises(RuntimeError):
        policy.park(GoneBackend(RuntimeError("boom")), "sim")


def test_park_stops_a_healthy_backend_once():
    b = FakeBackend()
    policy.park(b, "real")
    assert b.stops == 1


# --- TODO(daniel): limit_action -------------------------------------------------------------------
# Every input below is inside the docstring's valid domain: keys from STATE_NAMES, finite targets,
# now inside LIMITS, prev None or inside LIMITS and within MAX_LEAD of now, 0 < dt <= 0.1.

ARM = list(MAX_LEAD)  # lift, arm, wrist_yaw, wrist_pitch: the joints with a lead and a speed bound
FAR = {"lift": 1.1, "arm": 0.0, "wrist_yaw": 4.42, "wrist_pitch": -1.57, "gripper": 0.56}
PREV = {j: MID[j] + (0.5 * MAX_LEAD[j] if j in MAX_LEAD else 0.0) for j in STATE_NAMES}


@pytest.mark.xfail(**TODO)
def test_limit_action_keeps_the_keys():
    sub = {"lift": 0.9, "gripper": 0.0}
    assert set(policy.limit_action(sub, MID, None, None)) == set(sub)


@pytest.mark.xfail(**TODO)
@pytest.mark.parametrize("prev,dt", [(None, None), (PREV, 0.033)])
def test_limit_action_output_inside_limits_and_lead(prev, dt):
    out = policy.limit_action(dict(FAR, lift=50.0, arm=-50.0), MID, prev, dt)
    for j, v in out.items():
        assert LIMITS[j][0] <= v <= LIMITS[j][1], j
    for j in ARM:
        assert abs(out[j] - MID[j]) <= MAX_LEAD[j] + 1e-9, j


@pytest.mark.xfail(**TODO)
def test_limit_action_bounds_speed_from_prev():
    dt = 0.033
    out = policy.limit_action(dict(FAR), MID, PREV, dt)
    for j in ARM:
        assert abs(out[j] - PREV[j]) <= policy.MAX_SPEED[j] * dt + 1e-9, j


@pytest.mark.xfail(**TODO)
def test_limit_action_returns_a_target_that_meets_every_bound_unchanged():
    dt = 0.05
    ok = {j: PREV[j] + (0.5 * policy.MAX_SPEED[j] * dt if j in ARM else 0.0) for j in STATE_NAMES}
    assert policy.limit_action(dict(ok), MID, PREV, dt) == ok


@pytest.mark.xfail(**TODO)
def test_limit_action_without_prev_has_no_speed_bound():
    # 0.9 MAX_LEAD is far more than MAX_SPEED allows in any dt <= 0.1, yet legal with prev None.
    step = {j: MID[j] + (0.9 * MAX_LEAD[j] if j in ARM else 0.0) for j in STATE_NAMES}
    assert policy.limit_action(dict(step), MID, None, None) == step


@pytest.mark.xfail(**TODO)
@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_limit_action_never_passes_a_non_finite_target(bad):
    try:
        out = policy.limit_action(dict(MID, lift=bad), MID, None, None)
    except ValueError:
        return  # refusing is one of Daniel's two allowed answers
    for j, v in out.items():
        assert math.isfinite(v) and LIMITS[j][0] <= v <= LIMITS[j][1], j


# --- TODO(daniel): stop_reason --------------------------------------------------------------------


@pytest.mark.xfail(**TODO)
def test_stop_reason_on_a_gap_longer_than_max_gap():
    assert policy.stop_reason(MID, dict(MID), policy.MAX_GAP_S + 0.05)


@pytest.mark.xfail(**TODO)
def test_stop_reason_on_a_nan_in_the_measured_state():
    assert policy.stop_reason(dict(MID, arm=math.nan), dict(MID), 0.033)


@pytest.mark.xfail(**TODO)
@pytest.mark.parametrize("dt", [None, 0.033])
def test_stop_reason_none_on_nominal_input(dt):
    assert policy.stop_reason(MID, dict(MID), dt) is None
