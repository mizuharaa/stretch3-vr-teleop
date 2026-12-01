# Training and evaluation

Three tools, all run from the repo root:

- `tools/train.py` builds and runs one stock `lerobot-train` command (lerobot 0.4.4) for ACT or SmolVLA.
  It owns no training logic; lerobot does.
- `tools/evalstats.py` turns trial logs into success rates with Wilson intervals, and compares sim with real.
- `tools/dagger.py` holds two `TODO(daniel)` stubs for DAgger. Their tests in `tests/test_dagger.py` are
  strict xfails that define done.

## Order: ACT first, then SmolVLA

ACT is the baseline. It trains from scratch on our own feature names (`observation.state` 5,
`action` 7, cameras `wrist` and `head`), needs no hub weights, and its smoke run below fits in a few GB.
If ACT cannot learn a task from the demos, look at the demos and the task setup before reaching for a
bigger model; a bigger model is slower to train and will not make that problem easier to see. SmolVLA comes second: it fine-tunes `lerobot/smolvla_base`, which needs camera
renames, a blank third camera and padding (below), more GPU memory, and a hub download.

## Commands

```
# converted dataset first (tools/to_lerobot.py), then:
uv run python -m tools.train act --dataset data/stretch3_demos --repo-id local/stretch3_demos --dry-run
uv run python -m tools.train act --dataset data/stretch3_demos --repo-id local/stretch3_demos --name act_fetch
uv run python -m tools.train smolvla --dataset data/stretch3_demos --repo-id local/stretch3_demos --name smolvla_fetch --batch-size 4 --amp
# on Windows, with a local copy of the base (see problem 2 below):
uv run python -m tools.train smolvla --dataset data/stretch3_demos --repo-id local/stretch3_demos --name smolvla_fetch --policy-path data/smolvla_base
```

Flags: `--steps` (default 100000, lerobot's), `--batch-size` (default 8, lerobot's), `--name` (run folder
`data/train/<name>`, default the preset name; lerobot refuses an existing folder), `--amp`, `--device`
(default `cuda`), `--policy-path` (SmolVLA only: replaces `lerobot/smolvla_base` with a local folder),
`--dry-run` (print, do not run).

lerobot's parser only reads `--key=value` as one token; `--key value` is silently ignored. Every argument
`build_argv` emits after `lerobot-train` is one `--key=value` token, and `tests/test_train.py` checks it.

## CUDA on Windows

PyPI's Windows torch wheels are CPU-only, so `--with lerobot` alone gives no CUDA. The prefix that
`build_argv` emits, and that was run here:

```
uv run --no-project --python 3.10 --index https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match \
  --with torch==2.7.0 --with torchvision==0.22.0 --with lerobot==0.4.4 ...
```

`unsafe-best-match` lets uv take each package from whichever index has the best version (the PyTorch index
also mirrors numpy and friends at older versions). torch 2.7.0 / torchvision 0.22.0 are pinned so uv reuses
the cu128 wheels already in its cache and the env does not drift.

Measured (2026-11-30): this prefix with `lerobot==0.4.4` printed
`torch 2.7.0+cu128 cuda True NVIDIA GeForce RTX 5070 Ti Laptop GPU lerobot 0.4.4` (first run 3 min 47 s,
mostly downloads). With `lerobot[smolvla]==0.4.4` it printed `torch 2.7.0+cu128 cuda True`.

## Two Windows problems found in lerobot 0.4.4

**Status: training on this laptop is blocked until Daniel does one of the two fixes in problem 1.**
No change in this repo can fix it; patching lerobot is ruled out.

1. **Checkpoint symlink.** After saving a checkpoint, `lerobot/utils/train_utils.py:62` makes
   `checkpoints/last` a symlink. Without Windows Developer Mode (or admin) that raises
   `OSError: [WinError 1314] A required privilege is not held by the client: '000002' -> 'data\\train\\smoke_act\\checkpoints\\last'`.
   The checkpoint folder itself is written first and is complete, but the process exits 1, so a long run
   dies at its first checkpoint (`save_freq` 20000 by default). On this laptop Developer Mode is off
   (`AllowDevelopmentWithoutDevLicense` is not set). Two ways out, both outside this repo:
   - turn on Developer Mode (Settings, System, For developers), which lets a normal user make symlinks; or
   - train under WSL or Linux, where symlinks need no privilege.

   In the 2026-11-30 smoke run (numbers in "Measured" below) training reached 2/2 steps, checkpoint
   `000002` was written, and peak GPU memory was 4676 MiB; then the process exited 1 here. After the fix,
   re-run the smoke (How to verify, step 3) and the CUDA and parser checks in the same session.
2. **Hub id becomes a Windows path.** `configs/train.py:88` stores `--policy.path` as a `Path`, so on
   Windows `lerobot/smolvla_base` becomes `lerobot\smolvla_base`. The config still loads (the parser
   check below passed), but the weights load goes through `hf_hub_download(repo_id=str(path))`, and
   `huggingface_hub.utils.validate_repo_id("lerobot\\smolvla_base")` raises `HFValidationError`
   (measured). So SmolVLA training on Windows is expected to fail at "Creating policy". Not run. Way
   around it: `hf download lerobot/smolvla_base --local-dir data/smolvla_base`, then pass
   `--policy-path data/smolvla_base` to `tools.train` (a local folder takes the `os.path.isdir` branch).
   That path is untested: SmolVLA training has not been run with it. On Linux / WSL the hub id should work
   as is. SmolVLA training on Windows still also hits problem 1.

## 12 GB GPU

The RTX 5070 Ti Laptop has 12227 MiB. lerobot 0.4.4's training script has no gradient-accumulation option
(no "accumulat" anywhere in `scripts/lerobot_train.py` or `configs/train.py`; `Accelerator` is built
without `gradient_accumulation_steps`). Writing our own accumulation loop would be custom training logic,
so it is not done here. In order:

1. Lower `--batch-size`.
2. Add `--amp` (`--policy.use_amp=true`, `configs/policies.py:65`).
3. Rent a bigger GPU and run the same command there.

A smaller batch changes the optimisation, so note the batch size next to any result.

## SmolVLA camera pairing

`SMOLVLA_CAMERAS = {"wrist": "camera1", "head": "camera2"}` in `tools/train.py` becomes
`--rename_map={"observation.images.wrist": "observation.images.camera1", "observation.images.head": "observation.images.camera2"}`.

Checked against the installed code and the downloaded base config (parser check below):

- `smolvla_base` declares `observation.state` (6,) and `observation.images.camera1`, `camera2`, `camera3`,
  each (3, 256, 256). `make_policy` keeps a pretrained config's `input_features`
  (`policies/factory.py:471`, `if not cfg.input_features`), so those names stay; only `output_features`
  come from our dataset (action 7).
- `--policy.empty_cameras=1`: `validate_features` adds `observation.images.empty_camera_0`, and
  `prepare_images` (`modeling_smolvla.py:436`) appends one all-`-1` image with a zero mask for the first
  missing camera. Our two renamed cameras plus that blank one make three images, as in pretraining.
- State and action are zero-padded to `max_state_dim` / `max_action_dim` 32 (`pad_vector`, lines 475 and
  480), so our 5 and 7 fit; predicted actions are cut back to the dataset's action size (line 297). The
  base config's state shape of 6 is metadata only; normalisation uses our dataset's stats.

The async-inference server looks cameras up by the robot's camera name before any rename and ignores
the rename map saved in the checkpoint. So the policy client must advertise `camera1` / `camera2` for a
SmolVLA checkpoint (its `--cameras wrist=camera1 head=camera2`), and nothing for ACT. Keep the two maps
equal.

SmolVLA training: not run. SmolVLA inference: not verified (no SmolVLA checkpoint exists).

## Data and trials

- **Pilot gate.** Collect 50 demos of one task, train ACT, and run 20 trials before collecting the full
  150 demos per task. The pass bar is Daniel's call; a pilot that never succeeds means fix the task or
  the demos first, not collect more of them.
- **20 trials per task.** Wilson 95% intervals from `tools.evalstats.wilson`: 10/20 gives
  [0.299, 0.701] (width 0.401, the widest case), 16/20 gives [0.584, 0.919] (0.335), 20/20 gives
  [0.839, 1.000] (0.161). So 20 trials separate policies only when they differ by a lot; two policies
  at 0.5 and 0.7 overlap.
- **Trial log.** JSONL, one trial per line. The sim room writes it; a real trial is typed by hand:

  ```
  {"task": "fetch", "policy": "act_fetch_20k", "env": "real", "trial": 1, "seed": null, "success": true, "duration_s": 42.0, "note": ""}
  ```

  `success` must be JSON `true` / `false` and `env` must be `sim` or `real`; `read_trials` rejects anything
  else with the file and line number.

```
uv run python -m tools.evalstats summarize data/eval/*.jsonl
uv run python -m tools.evalstats simreal data/eval/*.jsonl [--task fetch]
```

## Sim vs real

Take 4 to 6 checkpoints of different quality (steps or demo counts), run each in sim and on the robot,
and ask whether sim ranks them the way real does.

- With `--task T`, one task. Without it, each policy's rate per env is the equal-weighted mean of its
  per-task rates over the tasks every compared policy has in both envs (printed as `tasks:`), so a task
  with more trials does not count for more. Tasks missing in one env are left out.
- Pearson r between sim and real rates (needs at least 3 policies, refused if either side is constant).
- MMRV (mean maximum rank violation): for each policy, the largest real-rate gap to another policy that
  sim orders the other way; then the mean. 0 means sim never swaps a pair; it is printed even when r is
  refused.

## What was and was not run (2026-11-30, this laptop)

Run: the tests; both `--dry-run` commands; the CUDA check for both env prefixes; the parser check for
both presets; the ACT smoke; `summarize` and `simreal` on a synthetic log.
Not run: any SmolVLA training or inference; any training past 2 steps; anything on real data, the real
robot or real trials.

---

### What changed

`tools/train.py` (preset dict, `build_argv`, CLI), `tools/evalstats.py` (Wilson, trial-log reader,
`summarize`, `simreal` with r and MMRV), `tools/dagger.py` (two `TODO(daniel)` stubs), their tests, and
this file.

### Why

To go from converted demos to a trained ACT baseline with one command, and to report success rates with
honest error bars. The training loop stays lerobot's; the DAgger loop is Daniel's.

### How to verify

1. `uv sync --locked && uv run pytest -q`
2. `uv run python -m tools.train act --dataset data/x --repo-id local/x --dry-run` (and `smolvla`)
3. Smoke (needs CUDA and a few minutes): record two short episodes with `teleop.record.Recorder`, convert
   them with `tools/to_lerobot.py --out data/smoke/ds --repo-id local/smoke`, then
   `uv run python -m tools.train act --dataset data/smoke/ds --repo-id local/smoke --steps 2 --batch-size 2 --name smoke_act`
   and read `data/train/smoke_act/checkpoints/000002/pretrained_model/config.json`.
4. `uv run python -m tools.evalstats summarize <log>` and `simreal <log>`.

### Measured (2026-11-30)

- Tests: 51 passed, 6 xfailed (27 passed on the base branch). Re-measured after the `--policy-path` and
  overlapping-log fixes.

The numbers below are from the 2026-11-30 run, before those two fixes; they were not re-run because the
symlink blocker would stop the smoke in the same place.

- CUDA: `torch 2.7.0+cu128`, `torch.cuda.is_available()` True, in both env prefixes.
- Parser check (installed lerobot 0.4.4 parser and `TrainPipelineConfig.validate()`, no training):
  act resolved `policy.type act`, no pretrained path, `chunk_size` 100; smolvla resolved
  `policy.type smolvla` from `lerobot\smolvla_base`, rename map wrist to camera1 and head to camera2,
  `empty_cameras` 1, `chunk_size` 50, `max_state_dim` / `max_action_dim` 32, `freeze_vision_encoder`
  and `train_expert_only` True. Both: dataset `local/smoke` at `data/smoke/ds`, `use_amp` True (the check
  passed `--amp`), `push_to_hub` False, `wandb.enable` False, device cuda.
- Smoke dataset: 2 synthetic episodes of 40 frames through `Recorder`, converted by `tools/to_lerobot.py`
  (80 frames).
- ACT smoke through `tools.train`, `--steps 2 --batch-size 2`: both steps ran and checkpoint
  `000002` was written, then the process **exited 1** on the `last` symlink (WinError 1314 above).
  Wall time 81.0 s including env start-up. GPU memory used, whole card: 1867 MiB before, 4676 MiB peak
  (nvidia-smi every 200 ms; other processes share the card). 51,597,191 parameters.
- Saved config: `type` act, input `observation.state` [5], `observation.images.head` [3, 240, 424],
  `observation.images.wrist` [3, 270, 480]; output `action` [7].
- `simreal` on a synthetic 4-policy log (tasks drawer and fetch, a sim-only task left out): r = 0.949,
  MMRV = 0.013. Synthetic numbers, they only show the tool runs.

### Questions an interviewer could ask

1. Why report Wilson intervals instead of plus or minus the normal-approximation standard error, and
   what does 20 trials per task actually let you claim?
2. Why average per-task rates with equal weight for the sim-vs-real comparison instead of pooling all
   trials, and when would pooling mislead you?
3. Your SmolVLA run renames `wrist` to `camera1` and adds a blank third camera. What breaks at
   inference if the robot client keeps sending `wrist`, and how would you notice?
