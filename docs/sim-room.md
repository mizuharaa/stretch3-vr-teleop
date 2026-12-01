# Sim room: a hospital room, three nursing tasks, and a scoring harness

`teleop/room.py` builds a MuJoCo hospital room around the packaged Stretch model, checks three
tasks for success, and runs it in-process as `RoomSim`. `tools/score.py` runs trials in it and
writes the shared trial log. `teleop.run --room <task>` loads the same room into the
child-process simulator so demos can be recorded in it.

## The room

Robot frame at the start: the base faces +x and the arm reaches out along -y. Everything a task
needs sits on the -y side of where the base parks, so the base can stay parked and only lift,
arm, wrist and gripper move.

| Thing | Shape | Size (estimate) |
|---|---|---|
| Supply cart | box | 0.50 x 0.40 m, top at 0.80 m |
| Overbed table | top 0.80 x 0.40 m on one column | top at 0.85 m, over the bed |
| Bed | box | 2.0 x 0.9 m, top at 0.55 m |
| Supply bottle (the item) | free-jointed cylinder | radius 0.03 m, height 0.10 m, 0.1 kg |

**Every size above is an estimate of a typical room, not a measurement.** They are named
constants at the top of `teleop/room.py` (`CART`, `TABLE`, `TABLE_POST`, `BED`, `ITEM_*`).
Everything is box and cylinder primitives; no downloaded meshes or textures.

| Task | Instruction (stored with demos later) | Base parks at | Item starts |
|---|---|---|---|
| `fetch` | Pick up the supply bottle from the cart and hold it up. | (-0.22, 0) | on the cart, straight out from the arm |
| `deliver` | Move the supply bottle from the cart onto the overbed table. | (0, 0) | on the cart; the table is on the other side of the arm |
| `floor` | Pick up the supply bottle from the floor. | (1.5, 0) | on the floor |

`build(task, seed=None, start=0)`: `start` picks one of 5 base offsets `(dx, dy, dyaw)` from
`START_POSES` (up to 5 cm and 0.05 rad, never toward the furniture); `seed` moves the item up to
`ITEM_JITTER_M` = 2 cm in x and y. `seed=None` means no jitter. Same arguments give the same
model. At all 15 task/start combinations (seed = start), one second of idle ticks after
`reset()` left no contact between the robot and any furniture and did not move the item
(scratch check, not a test).

How it is built: an XML that `<include>`s the packaged `stretch.xml` from outside the package
loses its mesh directory, so `build` loads `stretch.xml` with `mujoco.MjSpec`, adds the room
with `add_body` / `add_geom` / `add_light`, and compiles.

## Success checks

One pure predicate per task on plain numbers (`fetch_ok`, `deliver_ok`, `floor_ok`); every
threshold is a named constant and a choice, not a measurement:

- **fetch**: item bottom at least `CLEAR_M` = 5 cm above the cart top, item centre within
  `GRASP_M` = 5 cm of the grasp centre, and the gripper closed on something: its command below
  `EMPTY_MAX` = -0.15 (told to shut) while its reading stays strictly between `EMPTY_MAX` and
  `OPEN_MIN` = 0.2 (held open by the item). A scratch probe with gravity off read 0.530 open,
  -0.056 closed on the bottle and -0.241 closed on nothing; `OPEN_MIN` sits between the first
  two, `EMPTY_MAX` between the last two. The command matters because the home pose reads (and
  commands) -0.064, almost the same as closed on the bottle: by reading alone, a bottle resting
  beside a home-pose gripper looked held. `RoomSim` maps the gripper actuator's ctrl back to our
  range for the command (home ctrl 0 maps to -0.064), so the checkers stay pure functions of
  numbers.
- **deliver**: item centre inside the table top shrunk by `EDGE_M` = 3 cm, item bottom within
  `Z_TOL` = 1 cm of the table top, item speed below `REST_V` = 0.02 m/s, grasp centre farther than
  `RELEASE_M` = 10 cm from the item (let go). "Bottom" is centre z minus half-height, so a
  bottle lying on its side does not count as delivered.
- **floor**: item bottom at least `LIFT_M` = 10 cm above the floor, item centre within
  `GRASP_M` of the grasp centre, and the same gripper rule as fetch. A bottle resting on the
  bed next to an open gripper (0.53), a gripper closed on nothing (-0.24) or a home-pose gripper
  (-0.064, never commanded shut) used to read success; all three are now negative tests. "Lifted"
  is measured from the floor, so a bottle gripped while it lies on the bed (top 0.55) also counts.
- Still possible: a gripper commanded shut while the bottle sits between the fingers but is not
  carried (for example pinned against furniture) reads as held. MuJoCo contacts ("the item
  touches only the fingers") would close that, at the cost of no longer being a predicate on
  numbers alone.

`RoomSim.success()` is true only when the predicate held on every tick of the last `HOLD_S` =
1 s of sim time (a counter updated in `send`). A one-tick visit does not count.

What the tests can and cannot prove: `deliver` has a sim-level positive test because a
placement can be written straight into the item's free-joint state. `floor` has one with the
bottle placed between open fingers on the bed and the closing and lifting done in physics
(lift 0.50 to 0.62, arm 0.45): after 1.5 s of lift the check holds and `success()` is True.
The same bottle slipped out of the fingers 1.97 s after the lift started (scratch run), so the
packaged gripper's hold is weak. A bottle on the bed 4.6 cm from a home-pose gripper, along +y
or -y, stays not-success for 2 s (`2 * HOLD_TICKS`). **`fetch` has no sim-level positive
test**. **Whether any of the three tasks is solvable from its start
poses is not validated**: that needs Daniel's teleop demos in the room.

## RoomSim and time

`RoomSim(task, seed=None, start=0, cameras=False)` offers `SimRobot`'s backend contract
(`positions()`, `images()`, `send(Command)`, `stop()`) plus `poses()`, `success()`, `sim_time`,
`reset()` and `CONTROL_HZ = 30`. Joint reads and the gripper/base mappings mirror
`MujocoServer.pull_status` / `push_command` in the installed stretch_mujoco.

- The k-th `send` applies the command and steps physics until sim time reaches (k+1)/30 s:
  16 or 17 substeps of 0.002 s. 30 sends are exactly 1.000 s of sim time (tested to 1e-9).
- `send(Command())` keeps the previous joint targets, sets the base to zero, and still steps a tick.
- **Physics advances only inside `send`.** A caller that skips ticks freezes the world, so the
  inference latency of an async policy client is not modelled. All time in this lane is sim time;
  nothing sleeps.
- The model's 362 sensors (lidar) are switched off in `RoomSim` only; `build` leaves them on for
  the child-process simulator.
- `reset()` returns to the start state without recompiling (about 2 s per compile):
  `mj_resetData`, the `home` key's ctrl, then `SETTLE_S` = 2 s of physics toward that pose
  before sim time, the tick count and the hold counter go back to 0. So a trial starts at the
  home pose (lift 0.588, arm 0.100 right after reset), as demos do after the child-process
  simulator's `home()`, and no part of `duration_s` is homing. The key's qpos is no use here:
  in the compiled room it leaves every robot joint at 0. One reset took 0.19 s wall. The `home`
  key is looked up by name (index 720 of 722 here).
- `cameras=True` renders the D405 as `wrist` (270 x 480) and the D435i as `head` (424 x 240,
  rotated upright), BGR uint8 as `SimRobot.images()` gives them. Renderers are made once.

Things noticed, not fixed (not this lane's files): at head pan 0 the head camera looks along +x,
away from every task. The packaged model's base is slow: 0.1 m/s commanded gave about 0.023 m/s
(0.046 m in 2 s) in the package's own `scene.xml` as well as in the room.

## Scoring

```
uv run python -m tools.score --task fetch --controller idle --trials 5 --seed 0 --max-seconds 5 --log data/trials/idle.jsonl
uv run python -m tools.score --task fetch --controller waypoints --waypoints data/my_moves.json --trials 10 --seed 0
```

A controller is a callable `(positions, images, t) -> Command`, called once per tick with `t`
in sim seconds. `idle` returns `Command()`. `waypoints` plays a JSON list of
`{"hold_s": float, "targets": {joint: value}}` open loop; joint names must be in `LIMITS` and
`hold_s` > 0, or it stops with the waypoint index. **No waypoint file that solves a task is in
the repo**: Daniel writes those. Trial i uses seed S+i and start i % 5 and ends at success or at
`--max-seconds` of sim time. Each trial appends one line of the shared trial log:

```
{"task": str, "policy": str, "env": "sim", "trial": int, "seed": int, "success": bool, "duration_s": float, "note": str}
```

`policy` is `idle` or the waypoint file's stem; `duration_s` is sim seconds; `note` is
`start=<i % 5>`. The summary prints k/n and the Wilson 95% interval. The Wilson helper is a
private copy until `tools/evalstats.wilson` from the train-eval lane is merged.

## Recording demos in the room

```
uv run python -m teleop.run --room deliver --record
```

`SimRobot(model=...)` hands the compiled room to `StretchMujocoSimulator`, which pickles it into
its physics process. That simulator calls `home()` at start, so the robot starts at the task's
parking spot in the home pose (fetch: start pose [-0.22, 0, 0], lift read 0.586; `RoomSim.reset()`
gives 0.588). The task instruction is printed at start; storing it with the episode is not wired
into `teleop/record.py` yet.

## What changed

- `teleop/room.py` (new): room builder, `TASKS` with instructions, three checkers, `RoomSim`.
- `tools/score.py` (new): trial runner, `idle` and `waypoints` controllers, trial log, Wilson.
- `teleop/sim.py`: `SimRobot(model=None)`, passed to `StretchMujocoSimulator(model=...)`.
- `teleop/run.py`: `--room {fetch,deliver,floor}` (sim only).
- `tests/test_room.py` (new): 27 tests (counting each parametrized case).

## Why

Policies need a repeatable place to be scored, with a success signal that does not depend on a
person watching. The child-process simulator cannot report object poses or reset, so scoring
runs in-process, and the time contract keeps trial durations in sim time whatever the laptop is
doing. `--room` puts the same scene under teleop so demos and scoring share one world.

## How to verify

```
uv sync --locked
uv run pytest -q
uv run python -m tools.score --task fetch --controller idle --trials 5 --seed 0 --max-seconds 5 --log data/trials/idle.jsonl
```

## Measured in this run (2026-11-30, this laptop, shared with four other lanes)

- `uv run pytest -q`: 54 passed (27 existed before, 27 in `tests/test_room.py`).
- Idle scoring, `--task fetch --trials 5 --seed 0 --max-seconds 5`: 0/5, Wilson 95% [0.000, 0.434];
  5 log lines with all eight contract keys, seeds 0-4, each with `duration_s` 5.0. The run took
  15.6 s wall including five model builds.
- Waypoint scoring with a scratch lift-only file (`data/lift_only.json`, not committed),
  `--trials 2 --seed 0`: ran to the end, 0/2 (Wilson [0.000, 0.658]), each trial 20.0 sim s,
  `policy` = `lift_only`.
- One 20 s idle trial without cameras (build and reset excluded): fetch 12.0, deliver 11.1, floor
  12.5 sim seconds per wall second. Building a model plus its first reset took 2.0 to 2.5 s.
- Settling in `reset()`: lift read 0.568 after 1 s and 0.588 after 2 s of physics (the old reset
  started every trial at lift 0.000). One reset took 0.186 s wall (mean of 5).
- At all 15 task/start combinations, one idle second after `reset()`: no robot-furniture
  contact, item moved 0.0 m.
- Gripper probe (scratch, gravity off): 0.530 open, -0.056 closed on the bottle, -0.241 closed
  on nothing.
- Bed false positive (scratch, floor task, lift 0.50, arm 0.45, gripper left at home): with the
  bottle on the bed 4.6 cm from the grasp centre along +y (reading 0.042) or -y (reading -0.064),
  the old reading-only rule held all 60 ticks checked; the new rule never let `success()` turn
  True. A real grasp (close on the bottle, lift to 0.62) passed after 1.5 s; the bottle slipped
  out 1.97 s after the lift started.
- Earlier the same day (from the work order, not re-run): 1000 in-process steps took 5.28 s with
  sensors on and 0.18 s with sensors off.
- `SimRobot(headless=True, model=room.build("fetch"))` in the child-process simulator (a scratch
  probe, not committed, run twice): the model pickled to 93.2 MB and loaded; the simulator logged
  start pose [-0.22, 0, 0]; at sim t 1.76 s (11.5 s wall after start) `positions()` gave lift
  0.586, arm 0.100, gripper -0.064, and the base read (-0.225, 0.004, 0.002 rad). `stop()` ended
  the process cleanly ("simulated runtime= 1.7s"). Wall time 17.5 s including the model build.
  The interactive `teleop.run --room` loop (keyboard or Quest input) was not run.

## Questions an interviewer could ask

1. Why does `success()` need the predicate to hold for a full second instead of on one tick, and
   what failure would a one-tick check let through?
2. The harness steps physics only when the controller sends. What does that hide when you later
   score an async policy that takes 100 ms per inference, and how would you model it?
3. Your success thresholds and furniture sizes are guesses. How would you check that a policy
   scoring 80% here is not just exploiting a threshold, before trusting the number?
