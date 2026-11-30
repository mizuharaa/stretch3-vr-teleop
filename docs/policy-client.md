# Policy client: a LeRobot policy on our backends

Runs a policy served by LeRobot's async policy server (lerobot 0.4.4) on `--robot fake` or `--robot sim`.
`--robot real` exists but is **untested and gated**: it refuses to start until Daniel writes the two CORE
functions below. The base is always parked while a policy acts.

```
server (GPU box)                         client (this repo)
policy_server / fake_policy_server  <--gRPC-->  tools/policy_client.py
                                                  LeRobot's stock RobotClient
                                                  Stretch(Robot) adapter     tools/policy_client.py
                                                  teleop/policy.py           keys, parked base, gate, hooks
                                                  SimRobot / RealRobot / FakeBackend
```

## Files

| File | Env | What it does |
|---|---|---|
| `teleop/policy.py` | project | Key order, BGR to RGB, the parked base, the real-robot gate, where the two CORE hooks are called. No LeRobot or torch. |
| `tools/policy_client.py` | lerobot | Wraps our backend contract (`positions`, `images`, `send`, `stop`) in a LeRobot `Robot` and runs the stock `RobotClient`. |
| `tools/fake_policy_server.py` | lerobot | LeRobot's server class minus the model: answers each observation with "hold the observed joints" plus a non-zero base command. |
| `tests/test_policy.py` | project | Mapping, gate and wiring tests, plus the strict-xfail tests that define "done" for the CORE stubs. |

## Run

LeRobot, torch and grpc never enter the project venv. Run from the repo root:

```
# fake server: no model, proves the plumbing and the parked base
uv run --no-project --python 3.10 --with "lerobot[async]==0.4.4" \
    python -m tools.fake_policy_server --port 8080

# client on the fake backend (constant pose, black frames)
uv run --no-project --python 3.10 --with "lerobot[async]==0.4.4" \
    python -m tools.policy_client --robot fake --server localhost:8080 --checkpoint none --policy-device cpu

# client on the MuJoCo sim, headless (the stretch_mujoco revision pinned in uv.lock)
uv run --no-project --python 3.10 --with "lerobot[async]==0.4.4" --with "opencv-python==4.12.0.88" \
    --with "hello-robot-stretch-mujoco @ git+https://github.com/hello-robot/stretch_mujoco@c78d6a1cd79bb5ead1b679610299563c1a91124a" \
    python -m tools.policy_client --robot sim --server localhost:8080 --checkpoint none --policy-device cpu
```

Ctrl-C stops either process. The fake server ignores `--checkpoint`; the client still requires one.

The sim command pins `opencv-python`. stretch_mujoco asks for it unpinned (the resolver picks 5.x) while
lerobot brings `opencv-python-headless` 4.12.0.88, and both wheels install into the same `cv2/` folder
(35 files shared). Which wheel's files win depends on install order: in a reviewer's fresh resolution,
`import stretch_mujoco` failed with `AttributeError: partially initialized module 'cv2' has no attribute
'gapi_wip_gst_GStreamerPipeline'`; in the envs built for these notes it happened to import. Pinning the
GUI wheel to the headless one's version makes the two agree whatever the order.

A real policy uses LeRobot's own server on the GPU machine. SmolVLA needs the `smolvla` extra too
(not run in this lane):

```
uv run --no-project --python 3.10 --with "lerobot[async,smolvla]==0.4.4" \
    python -m lerobot.async_inference.policy_server --host 0.0.0.0 --port 8080
python -m tools.policy_client --robot sim --server <host>:8080 --policy-type act \
    --checkpoint <hub id or a path on the server> --task "..."
# SmolVLA fine-tuned with the train lane's rename map:
    ... --policy-type smolvla --cameras wrist=camera1 head=camera2
```

`--checkpoint` is resolved by the server, so a path means a path on the server's disk.
`--policy-device` (default `cuda`) is where the server runs the model.

### Camera names

LeRobot's `raw_observation_to_observation` looks images up under the robot's camera names before any
rename step, and the stock `RobotClient` sends an empty rename map that overrides the one saved in the
checkpoint. So the client must advertise the names the checkpoint was trained with: `wrist`/`head` (our
default) for ACT trained on our dataset, `--cameras wrist=camera1 head=camera2` for a SmolVLA fine-tuned
with that rename. A wrong name is a `KeyError` on the server, which the fake server cannot show.

### No Stretch in LeRobot

`lerobot/robots/` has no Stretch, and `RobotClient.__init__` builds its robot with
`make_robot_from_config(config.robot)`. The client replaces that function in `robot_client`'s namespace
with one that returns the adapter it already built, instead of registering a config class for LeRobot's
lookup. The client keeps its own reference to the adapter, so cleanup works even if `RobotClient()`
raises after `connect()`.

### Logs

LeRobot's async client and server create `logs/` in the current directory when they are imported. Both
tools `chdir` into `data/async` first, so those logs land in `data/async/logs/` (git-ignored).

## The parked base

`teleop.policy.command` always sends `base_v = base_w = 0`, whatever the policy outputs. A 50-step chunk at
30 Hz is about 1.7 s of open-loop motion; a mobile base driving blind for that long is a different risk
from an arm that moves inside its joint limits. This is a fixed scope rule for this phase, not a control
law; Daniel can lift it once there is a stop rule he trusts for the base.

## How it stops

- Ctrl-C, `kill` (SIGTERM) or Ctrl-Break on Windows: `main`'s `finally` calls `stop()` on the backend,
  which zeroes the base and stops the sim or `stretch_body`. On the real robot the run-stop button on the
  head is the hardware stop and does not depend on any of this code.
- A failed handshake (no server), an exception from `send_action`, or a `stop_reason`: the backend is
  stopped once.
- An exception from `get_observation` (a camera or the sim failing) does **not** stop the run. LeRobot's
  `control_loop_observation` catches every exception there, logs it and keeps looping. No new observation
  reaches the server, so no new chunk comes back: once the queue is empty this is the silent link of
  CORE item 3 below, not a `stop()`.
- A real console Ctrl-C (or Ctrl-Break) also reaches the sim's MuJoCo process, and stretch_mujoco may
  shut itself down before the client does. Its methods then raise `ConnectionError` or `EOFError`
  (`teleop.policy.SIM_GONE`): in `stop()`, where `teleop.policy.park` accepts them, or in the next
  `send_action`, where `main` treats them like Ctrl-C. Both only for the sim; for real and fake they
  still surface. The client closes the gRPC channel in its own `finally`, so a failed park cannot skip
  it. After Ctrl-Break, stretch_mujoco's own `atexit` hook still prints an ignored `BrokenPipeError`.
- stretch_mujoco (like stretch_body) installs its own Ctrl-C and SIGTERM handlers when it starts. The client
  takes them back right after the backend is built, so every stop goes through the same `finally`.
- On shutdown LeRobot's receive thread logs `Error receiving actions ... CANCELLED ... Channel closed!`.
  That is the channel being closed on purpose, not a fault.
- `stop_reason` returning a reason: `act` calls `stop()` and exits without sending that action.

## CORE: Daniel's, still open

The gate (`open_backend`) refuses `--robot real` with `SystemExit` before `RealRobot` is constructed,
because `RealRobot.__init__` starts the hardware and LeRobot's `RobotClient.__init__` calls `connect()`
immediately. It stays closed until both stubs stop raising `NotImplementedError`:

1. **`limit_action(targets, now, prev, dt)`**: how a policy target is bounded (joint limits, lead over the
   measured joint, speed from the previous target). Until it exists, sim and fake fall back to
   `state.clamp` with a warning; real refuses. The docstring lists the decisions with no test yet.
2. **`stop_reason(now, targets, dt)`**: when to stop. `dt` is the adapter's own `time.monotonic` gap
   between actions (None for the first); the action's chunk age is **not** observable, because the stock
   client hands the adapter only the action dict, never its timestamp.
3. **A watchdog for a silent link.** When the action queue runs dry or the server dies, no action arrives
   and `send_action` is never called, so `stop_reason` never runs. The arm then holds its last position
   target and the base is already zero. A failing `get_observation` ends up here too: LeRobot catches
   its exception and keeps looping, the server gets no observation and the queue drains. Whether that
   is enough, or a timer must call `stop()`, is Daniel's decision.

`MAX_SPEED` and `MAX_GAP_S` in `teleop/policy.py` are placeholders for him to choose.

## Not tried

- The robot's onboard PC running the client would need lerobot plus CPU torch there. Not tried.
- `--robot real` end to end: gated, never run.
- A real checkpoint through LeRobot's own server: not run in this lane.

## What changed

`teleop/policy.py` (new), `tools/policy_client.py`, `tools/fake_policy_server.py`, `tests/test_policy.py`,
this file. No existing file was edited.

After review: the sim command pins `opencv-python==4.12.0.88`; `teleop.policy.park` and `main` tolerate
a sim that already shut itself down on Ctrl-C, and the client closes its channel in its own `finally`;
the stop rules now say that an observation failure does not stop the run.

## Why

To run a trained LeRobot policy on the sim with the same backend contract teleop uses, and to keep the
two safety decisions in Daniel's hands: the real robot cannot start until he writes them.

## How to verify

```
uv sync --locked && uv run pytest -q
```

Then the fake round trip above (server, then client for about 10 s, Ctrl-C both). The client's stop line
reports how many commands the fake backend got and every distinct base command it saw.

## Measured

All on 2026-11-30, this laptop (Windows 11), lerobot 0.4.4, stretch_mujoco at c78d6a1, fake server on
localhost:8080, actions-per-chunk 50, fps 30.

| Check | Result |
|---|---|
| `uv run pytest -q` | 51 passed, 13 xfailed (27 passed before this lane) |
| Fake round trip, 10.0 s of control loop, stopped with Ctrl-C | 221 commands sent; every base command (0.0, 0.0) while the server sent (0.2, 0.5); `stop()` called once; client and server exit 0; port 8080 free afterwards |
| Same, stopped with Ctrl-Break (Windows' terminate), after the `park` fix | 222 commands; base (0.0, 0.0); `stop()` once; client and server exit 0xC000013A (STATUS_CONTROL_C_EXIT, measured on the `uv` process; the client inside still printed its stop line); port free |
| Sim round trip (headless, cameras on), 10.0 s of control loop, Ctrl-C, five runs after the review fixes | 225 to 233 commands; base (0.0, 0.0); `stop()` once; client and server exit 0 in all five; port free. Shutdown paths seen: sim still running at park (2), sim already down at park, `ConnectionError` accepted (2), sim down mid-loop then at park (1) |
| Same sim run with only the `park` fix (one run) | client exit 1: the sim's `ConnectionError` came out of `send_action`, which led to the mid-loop fix |
| Sim, Ctrl-Break, after the fixes | 217 commands; base (0.0, 0.0); `stop()` once, sim already down (`BrokenPipeError` accepted); exit 0xC000013A as above |
| Client with no server running | exit 1, `no policy server at localhost:8080`, `stop()` called once, 0 commands |
| Camera names through LeRobot's `raw_observation_to_observation`, policy features `observation.images.camera1/camera2` | with `--cameras wrist=camera1 head=camera2`: OK, state (1, 5), images (1, 3, 224, 224); without: `KeyError 'observation.images.wrist'` |
| `teleop.robot` imported in any client run (`-X importtime`) | 0 times |
| `logs/` at the repo root after the runs | none; upstream logs are in `data/async/logs/` |
| Startup, launch to first control-loop tick | fake about 18 s, sim about 35 to 41 s (env, imports, sim boot) |

Not run: a real checkpoint, LeRobot's own policy server, SmolVLA, `--robot real`, anything on the robot.

How the smokes were driven (scratch scripts, not committed): the client ran in its own hidden console and
got a real Ctrl-C there, the way a terminal delivers it. A small wrapper re-enabled Ctrl-C handling first
(the agent's process tree starts with it ignored; a normal terminal does not) and, for the sim, counted
what `SimRobot.send` received.

## Questions an interviewer could ask

1. Why does the real-robot gate sit in `open_backend` and not in the first `send_action`?
2. The policy outputs a base velocity. Why throw it away, and what would you need before using it?
3. If the policy server dies mid-chunk, what does the robot do, and which part of the code decides that?
