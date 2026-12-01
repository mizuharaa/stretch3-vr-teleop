# Dataset: episodes to LeRobot, checked and replayable

Three tools sit between `teleop/record.py` and training:

```
episodes/ep_*/data.npz + wrist.mp4 + head.mp4      (teleop.run --record)
  -> tools/to_lerobot.py     validate, resample to one fps, write a LeRobot v3.0 dataset
  -> tools/check_dataset.py  check meta/info.json against what teleop records
  -> tools/replay.py         play an episode's actions back into the sim and compare joints
```

`tools/episodes.py` holds the shared parts (load + validate, cross-episode check, resampling).
It imports only numpy and cv2, because `to_lerobot.py` runs by path in a throwaway env that has
lerobot but not this project.

## Run

```
uv run --no-project --python 3.10 --with lerobot==0.4.4 python tools/to_lerobot.py episodes --task "pick up the cup" --out data/stretch3_demos
uv run python -m tools.check_dataset data/stretch3_demos --fps 30 --episodes episodes
uv run python -m tools.replay episodes/ep_<stamp> --headless
```

## Why the converter resamples

LeRobot stamps frame i at `i / fps` and takes one integer fps for the whole dataset. The teleop
loop targets 30 Hz but ran at 22-26 Hz in the sim, so writing rows as they are would label a
26 Hz demo as 30 Hz and play it about 15% fast.

The converter puts every episode on an exact `--fps` grid (default 30) by zero-order hold: output
tick k, at `t[0] + k / fps`, takes the latest recorded row at or before it. Slow stretches repeat
rows; fast stretches drop them. The same row indices pick state, action and the frame from each
video, so row i and frame i stay together. Output length is `floor((t[-1] - t[0]) * fps) + 1`.

A 1 µs tolerance absorbs the float error of subtracting a large `time.monotonic()` start; it is
far below one tick (33 ms) and is what makes absolute and relative timestamps give the same indices.

Not built: a mode that keeps each episode's native rate. LeRobot needs one fps across episodes.

### Caveat: wall time is not sim time

`t` is wall-clock seconds from `time.monotonic()`. On the real robot that is the time the robot
moved in, so resampling on `t` is exact. In the sim, MuJoCo's physics clock does not have to
match wall time, so for sim demos the resampled dataset is true to the wall clock, not to
simulated physics time.

## What gets rejected before a dataset is written

`load` raises a message naming the episode when: `t` not one-dimensional; fewer than 2 rows; `t`
not finite or not strictly increasing; `state` or `action` not `(N, len(names))`; NaN or inf in state or action;
a video whose decoded frame count differs from the row count (frames are counted by decoding,
not from container metadata). `check_same` rejects episodes whose names, cameras or frame shapes
differ from the first one.

## check_dataset reads only the dataset's metadata

It reads `meta/info.json` and checks: `codebase_version == "v3.0"` (what lerobot 0.4.4 writes),
`fps`, `observation.state` dtype float32 and shape `[5]` with the names from `teleop.record.STATE_NAMES`, `action`
float32 shape `[7]` with `ACTION_NAMES`, `observation.images.wrist` and `.head` present as 3-channel video,
positive totals, and with `--episodes` the episode count and the summed resampled frame count.
The converter builds its schema from the files, so an episode set missing a camera converts,
and this check is what rejects it (`observation.images.<cam> missing`): run it before training.
It decodes no dataset frame; decoding the dataset was proven with the LeRobot probe below.
`--episodes` does decode the source MP4s, because `tools.episodes.load` counts their frames.

## Replay is a diagnostic, not a reproduction

`replay` sends action row i at the absolute deadline `start + (t[i] - t[0])` (a late tick goes out
at once and is not carried into the next sleep), and reads joint positions just before each send,
the same point `teleop.run` sampled the recorded state. It prints per-joint max and mean
`|replayed - recorded|`.

Before the first row, `settle` drives the joints to the first recorded state (base still),
re-sending that target every 0.1 s because the sim's startup home keyframe can overwrite a single
send, and starts the replay once every joint is within 0.01 of it (m for lift/arm, rad otherwise).
If any joint is still off after 20 s it raises and names those joints. That fixes the start pose
only: the sim keeps its own physics clock and the rest of its state, so these numbers show how far
open-loop replay drifts; they are not a reproduction error.

## Measured (2026-11-30, this laptop)

Tests: `uv run pytest -q` -> 60 passed (27 before this lane), measured in the same session as the
replay runs below.

Conversion of two synthetic episodes written by `Recorder` with jittered ~26 Hz timestamps starting
at t = 5000 s (scratch script, not committed), lerobot 0.4.4, exit 0:

```
ep_20261130_161117_720: measured 26.1 Hz, rows in 70, frames out 80, rows repeated 11, rows dropped 1
ep_20261130_161117_922: measured 25.9 Hz, rows in 50, frames out 57, rows repeated 8, rows dropped 1
wrote 2 episodes at 30 fps to data\chk_ds
```

(The first line was cut from the run log by a `tail`; it is recomputed with the same
`load` + `resample_indices` in the project venv. The second line, recomputed the same way, matches
the converter's printed line exactly, and the probe below shows 80 frames in episode 0.)

`tests/fixtures/dataset_info.json` is the `meta/info.json` of an earlier conversion the same day
(two episodes, 156 frames). This run's `info.json` is identical to it except `total_frames`.

```
$ uv run python -m tools.check_dataset data/chk_ds --fps 30 --episodes data/chk_eps    # exit 0
OK data\chk_ds: v3.0, 30 fps, 2 episodes, 137 frames
$ uv run python -m tools.check_dataset data/chk_ds --fps 25 --episodes data/chk_eps    # exit 1
FAIL fps 30 != 25
FAIL total_frames 137 != 115 from the episodes
```

LeRobot probe (`LeRobotDataset("local/stretch3_demos", root="data/chk_ds")`, 137 frames,
2 episodes, 30 fps, v3.0; first and last frame of each episode, both cameras decoded by pyav;
the synthetic frames are flat grey, so the mean shows which source frame was decoded):

| index | episode | frame | state | action | wrist image (mean) | head image (mean) |
|---|---|---|---|---|---|---|
| 0 | 0 | 0 | (5,) float32 | (7,) float32 | (3, 270, 480) float32 (0.0) | (3, 240, 424) float32 (0.9778) |
| 79 | 0 | 79 | (5,) float32 | (7,) float32 | (3, 270, 480) float32 (0.2523) | (3, 240, 424) float32 (0.719) |
| 80 | 1 | 0 | (5,) float32 | (7,) float32 | (3, 270, 480) float32 (0.0) | (3, 240, 424) float32 (0.9778) |
| 136 | 1 | 56 | (5,) float32 | (7,) float32 | (3, 270, 480) float32 (0.1739) | (3, 240, 424) float32 (0.7935) |

Sim replay: one headless episode recorded with `SimRobot(headless=True, cameras=True)` +
`Recorder` (scratch script), 3 s, lift target ramped up 0.1 m over 2 s: 78 rows at 25.8 Hz,
recorded lift 0.5633 -> 0.6199 m. `uv run python -m tools.replay <ep> --headless` with the
current `settle` + `replay`, run twice back to back, both exit 0:

```
replay diagnostics (|replayed - recorded| position, m for lift/arm, rad otherwise)
                run 1                     run 2
  lift         max 0.0164  mean 0.0094   max 0.0159  mean 0.0094
  arm          max 0.0012  mean 0.0005   max 0.0012  mean 0.0005
  wrist_yaw    max 0.0033  mean 0.0008   max 0.0035  mean 0.0009
  wrist_pitch  max 0.0049  mean 0.0045   max 0.0049  mean 0.0046
  gripper      max 0.0006  mean 0.0003   max 0.0007  mean 0.0003
```

Run 1 also printed stretch_mujoco's own warning `Timeout: Joint lift is still moving after 5.0.`
during sim startup; `settle` still converged and the run finished normally. Run 2 did not print it.

A sim script on Windows needs `if __name__ == "__main__":`: `SimRobot` starts MuJoCo in a spawned
process, and without the guard the child re-runs the script and fails with a `freeze_support` error.

## What changed

- `tools/episodes.py` (new): load + validate one episode, check episodes agree, measured rate,
  zero-order-hold resample indices, and a frame picker that decodes each frame once.
- `tools/to_lerobot.py`: validates before creating the dataset, resamples to `--fps`, prints
  rows in / frames out / repeated / dropped per episode. lerobot is imported inside `main()`.
  The old ">10% off" warning is gone; resampling replaces it.
- `tools/check_dataset.py` (new): metadata checker, one line per failure, exit 1 on any.
- `tools/replay.py` (new): settles the sim to the recorded start pose, then open-loop replay into
  `SimRobot` with drift diagnostics.
- Tests: `test_episodes.py`, `test_check_dataset.py`, `test_replay.py`, fixture from a real run.

## Why

The old converter declared 30 fps for data recorded at 22-26 Hz, so every timestamp in the
dataset was wrong, and it trusted the files without checking them. A policy trained on that learns
the wrong speed. The checker and replay give two cheap ways to catch a bad dataset before training.

## How to verify

1. `uv sync --locked && uv run pytest -q`
2. Record or synthesise episodes, run the converter command above, read the per-episode lines.
3. `uv run python -m tools.check_dataset <out> --fps 30 --episodes <episodes>` prints OK.
4. Load `<out>` with `LeRobotDataset` and index a frame of each episode.
5. `uv run python -m tools.replay <ep> --headless` and read the diagnostics.

## Questions an interviewer could ask

1. Why zero-order hold instead of interpolating state and action between rows? (Video frames
   cannot be interpolated honestly, and the same index must pick the frame and the row.)
2. Your sim demos are resampled on wall-clock time. When does that differ from physics time, and
   what would you change to resample on sim time instead?
3. Replay drifts up to 1.6 cm on the lift (max 0.0164 and 0.0159 m over two runs, mean 0.0094 m). Is that a bug in replay or in the recording, and how
   would you tell the difference?
