"""Hospital room: checkers on plain numbers, the built scene, RoomSim's time contract, and the score harness.

Each RoomSim compiles its model once per module (about 2.5 s each); tests call reset() instead of rebuilding.
"""

import json

import numpy as np
import pytest

from teleop import room
from teleop.room import (
    CART_TOP,
    CLEAR_M,
    EDGE_M,
    EMPTY_MAX,
    GRASP_M,
    HOLD_S,
    ITEM_HALF_H,
    LIFT_M,
    OPEN_MIN,
    RELEASE_M,
    REST_V,
    TABLE_RECT,
    TABLE_TOP,
    Z_TOL,
    RoomSim,
    deliver_ok,
    fetch_ok,
    floor_ok,
)
from teleop.state import Command
from tools import score

H = ITEM_HALF_H
X0, X1, Y0, Y1 = TABLE_RECT
ON_TABLE = np.array([(X0 + X1) / 2, (Y0 + Y1) / 2, TABLE_TOP + H])  # centre of the table top, resting
HOLD_TICKS = round(HOLD_S * RoomSim.CONTROL_HZ)
SHUT = -0.376  # gripper command fully closed, our range
HOME = -0.064  # gripper reading and command at the home pose (sim ctrl 0)


# --- checkers on plain numbers -------------------------------------------------------------------------


def test_fetch_true_when_lifted_held_and_closed():
    item = np.array([0.0, -0.7, CART_TOP + CLEAR_M + H + 0.01])
    assert fetch_ok(item, H, item + [0, 0, 0.01], OPEN_MIN - 0.1, SHUT)


def test_fetch_false_cases():
    lifted = np.array([0.0, -0.7, CART_TOP + CLEAR_M + H + 0.01])
    resting = np.array([0.0, -0.7, CART_TOP + H])
    assert not fetch_ok(resting, H, resting, OPEN_MIN - 0.1, SHUT)  # near the grasp centre but not lifted
    assert not fetch_ok(lifted, H, lifted + [0, 0, GRASP_M + 0.01], OPEN_MIN - 0.1, SHUT)  # lifted, far from the grasp
    assert not fetch_ok(lifted, H, lifted, OPEN_MIN + 0.1, SHUT)  # gripper open: not holding it
    assert not fetch_ok(lifted, H, lifted + [0.046, 0, 0], EMPTY_MAX - 0.09, SHUT)  # closed on nothing (-0.24)
    assert not fetch_ok(lifted, H, lifted, HOME, HOME)  # home gripper: reads like a grasp but never closed


def test_floor_true_and_false():
    lifted = np.array([1.5, -0.65, LIFT_M + H + 0.01])
    on_floor = np.array([1.5, -0.65, H])
    assert floor_ok(lifted, H, lifted, OPEN_MIN - 0.1, SHUT)
    assert not floor_ok(on_floor, H, on_floor, OPEN_MIN - 0.1, SHUT)  # near the grasp centre but not lifted
    assert not floor_ok(lifted, H, lifted + [GRASP_M + 0.01, 0, 0], OPEN_MIN - 0.1, SHUT)  # lifted, far from the grasp
    # Resting on the bed (top 0.55) beside an open gripper (0.53): lifted and near, but not held.
    on_bed = np.array([1.5, -0.65, 0.55 + H])
    assert not floor_ok(on_bed, H, on_bed, 0.53, 0.53)
    # ...nor beside a gripper closed on nothing (-0.24), 4.6 cm away: the case Codex reproduced in physics.
    assert not floor_ok(on_bed, H, on_bed + [0.046, 0, 0], -0.24, SHUT)
    # ...nor beside a home-pose gripper (reads -0.064, near "closed on the bottle"): Codex's round-3 case.
    assert not floor_ok(on_bed, H, on_bed + [0.046, 0, 0], HOME, HOME)


def test_deliver_true_when_resting_on_table_and_released():
    assert deliver_ok(ON_TABLE, H, 0.0, ON_TABLE + [0, 0, RELEASE_M + 0.05])


def test_deliver_false_cases():
    away = ON_TABLE + [0, 0, RELEASE_M + 0.05]
    beside = np.array([X1 + 0.05, ON_TABLE[1], ON_TABLE[2]])  # table height, outside the top
    assert not deliver_ok(beside, H, 0.0, beside + [0, 0, RELEASE_M + 0.05])
    assert not deliver_ok(np.array([X1 - EDGE_M / 2, *ON_TABLE[1:]]), H, 0.0, away)  # on the edge strip
    assert not deliver_ok(ON_TABLE, H, 0.0, ON_TABLE + [0, 0, RELEASE_M - 0.01])  # still in the gripper
    assert not deliver_ok(ON_TABLE + [0, 0, Z_TOL + 0.01], H, 0.0, away)  # hovering above the top
    assert not deliver_ok(ON_TABLE, H, REST_V + 0.01, away)  # still moving


# --- the built scene -----------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def sims():
    s = {task: RoomSim(task) for task in room.TASKS}
    yield s
    for sim in s.values():
        sim.stop()


def test_build_has_the_room_for_every_task(sims):
    for task, sim in sims.items():
        for body in ("bed", "overbed_table", "supply_cart", "item"):
            assert sim.model.body(body).id > 0, (task, body)
        assert sim.model.geom("floor").id >= 0
        assert room.TASKS[task].instruction


def test_seed_jitters_the_item_and_same_args_give_the_same_model():
    a, b, c = room.build("fetch", seed=1), room.build("fetch", seed=1), room.build("fetch", seed=2)
    pos = lambda m: m.body("item").pos.copy()  # noqa: E731
    assert np.array_equal(pos(a), pos(b))
    assert not np.allclose(pos(a), pos(c))
    assert np.array_equal(a.body("base_link").pos, b.body("base_link").pos)


def test_start_picks_a_robot_pose():
    assert len(room.START_POSES) == 5
    base = lambda m: m.body("base_link").pos.copy()  # noqa: E731
    assert not np.allclose(base(room.build("floor", start=0)), base(room.build("floor", start=1)))


# --- RoomSim -------------------------------------------------------------------------------------------


def test_reset_starts_at_the_home_pose_at_time_zero(sims):
    for task, sim in sims.items():
        for _ in range(10):
            sim.send(Command({"lift": 0.3, "arm": 0.3}))
        sim.reset()
        p = sim.positions()
        assert p["lift"] == pytest.approx(sim.data.actuator("lift").ctrl[0], abs=0.02), task  # home target 0.6
        assert p["arm"] == pytest.approx(sim.data.actuator("arm").ctrl[0], abs=0.02), task
        assert sim.sim_time == 0.0 and sim.ticks == 0 and not sim.success(), task


def test_thirty_sends_are_one_second(sims):
    sim = sims["fetch"]
    sim.reset()
    t0 = sim.sim_time
    for _ in range(30):
        sim.send(Command())
    assert abs(sim.sim_time - t0 - 1.0) < 1e-9


def test_idle_second_leaves_the_item_and_does_not_succeed(sims):
    for task, sim in sims.items():
        sim.reset()
        start = sim.poses()["item"][:3].copy()
        for _ in range(30):
            sim.send(Command())
        assert np.linalg.norm(sim.poses()["item"][:3] - start) < 0.01, task
        assert not sim.success(), task


def _put_item(sim, xyz):
    q = sim.data.qpos[sim.item_qpos : sim.item_qpos + 7]
    q[:3], q[3:] = xyz, (1, 0, 0, 0)
    sim.data.qvel[sim.item_dof : sim.item_dof + 6] = 0


def test_deliver_succeeds_after_holding_on_the_table(sims):
    sim = sims["deliver"]
    sim.reset()
    _put_item(sim, ON_TABLE)
    for _ in range(HOLD_TICKS + 5):
        sim.send(Command())
    assert sim.success()


def test_deliver_one_tick_visit_does_not_succeed(sims):
    sim = sims["deliver"]
    sim.reset()
    start = sim.poses()["item"][:3].copy()
    _put_item(sim, ON_TABLE)
    sim.send(Command())
    assert not sim.success()  # one tick on the table
    for _ in range(HOLD_TICKS - 2):
        sim.send(Command())
    assert not sim.success()  # HOLD_TICKS - 1 ticks: still one short
    sim.send(Command())
    assert sim.success()  # exactly HOLD_TICKS
    _put_item(sim, start)
    for _ in range(HOLD_TICKS + 5):
        sim.send(Command())
        assert not sim.success()


def test_deliver_falling_past_the_table_never_succeeds(sims):
    sim = sims["deliver"]
    sim.reset()
    _put_item(sim, [X1 + 0.06, ON_TABLE[1], TABLE_TOP + 0.4])  # beside the top, falls past its height
    for _ in range(2 * HOLD_TICKS):
        sim.send(Command())
        assert not sim.success()
    assert sim.poses()["item"][2] < TABLE_TOP  # it really fell past


@pytest.mark.parametrize("dy", [0.046, -0.046])
def test_floor_bottle_on_bed_beside_home_gripper_never_succeeds(sims, dy):
    # Codex's round-3 repro: the home gripper reads -0.064, inside the "closed on something" band.
    sim = sims["floor"]
    sim.reset()
    reach = Command({"lift": 0.50, "arm": 0.45})  # gripper left at home: never commanded shut
    for _ in range(60):
        sim.send(reach)
    g = sim.poses()["grasp"]
    _put_item(sim, [g[0], g[1] + dy, 0.55 + H])  # on the bed (top 0.55), 4.6 cm from the grasp centre
    for _ in range(2 * HOLD_TICKS):
        sim.send(reach)
        assert not sim.success()
    assert np.linalg.norm(sim.poses()["item"][:3] - sim.poses()["grasp"]) <= GRASP_M  # still near: only the grip fails


def test_floor_real_grasp_and_lift_succeeds(sims):
    # The bottle is placed between open fingers on the bed; closing and lifting are physics.
    sim = sims["floor"]
    sim.reset()
    for _ in range(60):
        sim.send(Command({"lift": 0.50, "arm": 0.45, "gripper": 0.56}))
    g = sim.poses()["grasp"]
    _put_item(sim, [g[0], g[1], 0.55 + H])
    for _ in range(15):
        sim.send(Command({"gripper": 0.56}))
    for _ in range(30):
        sim.send(Command({"gripper": SHUT}))
    for _ in range(45):
        sim.send(Command({"lift": 0.62, "gripper": SHUT}))
    assert sim.poses()["item"][2] - H > 0.55 + 0.05  # off the bed, in the gripper
    assert sim.success()


def test_lift_target_moves_lift_and_base_velocity_moves_base(sims):
    sim = sims["fetch"]
    sim.reset()
    lift0 = sim.positions()["lift"]
    for _ in range(30):
        sim.send(Command({"lift": lift0 + 0.2}))
    assert sim.positions()["lift"] > lift0 + 0.15
    base1 = sim.poses()["base"][:2].copy()
    for _ in range(30):
        sim.send(Command(base_v=0.1))
    # The packaged model's wheels slip: about 0.023 m/s for 0.1 m/s commanded, in its stock scene too.
    assert sim.poses()["base"][0] - base1[0] > 0.01  # forward is +x at start pose 0


def test_cameras_give_bgr_frames_with_simrobot_shapes():
    sim = RoomSim("fetch", cameras=True)
    try:
        sim.send(Command())
        img = sim.images()
    finally:
        sim.stop()
    assert set(img) == {"wrist", "head"}
    assert img["wrist"].shape == (270, 480, 3) and img["head"].shape == (424, 240, 3)  # head upright
    assert all(v.dtype == np.uint8 for v in img.values())


# --- score harness ---------------------------------------------------------------------------------------


def test_waypoints_play_a_lift_move(sims, tmp_path):
    f = tmp_path / "lift.json"
    f.write_text(json.dumps([{"hold_s": 0.5, "targets": {"lift": 0.75}}, {"hold_s": 1.5, "targets": {"lift": 0.9}}]))
    sim = sims["fetch"]
    sim.reset()
    ok, dur = score.trial(sim, score.waypoints(f), max_seconds=2.0)
    assert not ok and dur == 2.0
    assert abs(sim.positions()["lift"] - 0.9) < 0.02


@pytest.mark.parametrize(
    "bad",
    [
        [{"hold_s": 1.0, "targets": {"elbow": 0.1}}],
        [{"hold_s": 0.0, "targets": {"lift": 0.5}}],
        [{"hold_s": -1.0, "targets": {"lift": 0.5}}],
        [],
    ],
)
def test_waypoints_reject_bad_files(tmp_path, bad):
    f = tmp_path / "bad.json"
    f.write_text(json.dumps(bad))
    with pytest.raises(ValueError):
        score.waypoints(f)


def test_idle_trial_runs_to_max_seconds_of_sim_time(sims):
    sim = sims["floor"]
    sim.reset()
    ok, dur = score.trial(sim, score.idle, max_seconds=2.0)
    assert not ok and dur == 2.0
    assert sim.sim_time == pytest.approx(2.0, abs=1e-9)


def test_main_logs_the_trial_contract(tmp_path, monkeypatch, sims):
    monkeypatch.setattr(score, "RoomSim", lambda task, seed, start: sims[task])  # reuse the compiled model
    sims["fetch"].reset()
    log = tmp_path / "t.jsonl"
    score.main(["--task", "fetch", "--controller", "idle", "--trials", "1", "--seed", "3", "--max-seconds", "1", "--log", str(log)])
    (row,) = [json.loads(line) for line in log.read_text().splitlines()]
    assert row == {
        "task": "fetch", "policy": "idle", "env": "sim", "trial": 0, "seed": 3,
        "success": False, "duration_s": 1.0, "note": "start=0",
    }


def test_wilson_47_of_60():
    lo, hi = score._wilson(47, 60)
    assert (round(lo, 3), round(hi, 3)) == (0.664, 0.869)
    assert score._wilson(0, 5)[0] == 0.0 and score._wilson(5, 5)[1] == 1.0  # no -0.000 from float noise
