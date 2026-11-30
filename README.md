# stretch3-vr-teleop

Meta Quest 3 teleoperation for a Hello Robot Stretch 3, developed against Hello Robot's MuJoCo
simulator first. Two modes:

- **Joystick mode**: left stick drives the base, right stick moves lift (up/down) and arm
  (left/right), B swaps the right stick to the wrist, trigger squeeze closes the gripper.
- **Pose mode** (right stick click toggles it): while the grip is held, hand up/down moves the lift,
  forward/back moves the arm, twist about vertical moves the wrist (`teleop/pose.py`). No IK solver:
  Stretch's joints are already Cartesian. `tests/test_pose.py` holds its invariants.

Buttons follow the G1 PICO layout (`g1-pico-teleop`): A = pause/resume, right stick click =
joystick/pose, B = wrist mode, X = start recording / save it, Y = discard it. Toggles ignore a
re-press within 0.25 s.

Safety behaviour, both modes:

- Every session starts PAUSED; nothing moves until A is pressed.
- The right grip is a deadman (engage at 0.6, release at 0.4). Releasing it freezes the arm joints where
  they are; the gripper keeps its squeeze.
- Releasing a stick stops that joint where it is, instead of coasting to a target that ran ahead.
- No target may lead its measured joint by more than `state.MAX_LEAD`, which also caps tracking glitches.
- Engaging never moves the gripper; the trigger takes over only after it moves.
- With the Quest, no new headset frame for 0.2 s counts as a released grip (untested until the headset).

## Pipeline

```
Quest 3 (XRoboToolkit app) --Wi-Fi--> XRoboToolkit PC service
  -> teleop/quest.py     controller frame (or teleop/keyboard.py without a headset)
  -> teleop/joystick.py  / teleop/pose.py   frame -> joint targets + base velocity
  -> teleop/sim.py       stretch_mujoco          (--robot sim, default)
     teleop/robot.py     stretch_body on the robot (--robot real, untested on hardware)
  -> teleop/record.py    --record: episodes/ep_*/data.npz + wrist.mp4 + head.mp4, one row per tick
  -> tools/to_lerobot.py on the laptop: episodes -> LeRobot dataset for ACT / diffusion policy
```

Everything except `to_lerobot.py` runs on the robot (one Wi-Fi hop). Recording has no torch or
LeRobot dependency; conversion happens later on the laptop.

Recorded per tick: `state` = measured lift, arm, wrist_yaw, wrist_pitch, gripper; `action` = the
commanded targets for the same joints (a joint with no target holds its measured position) plus
base_v, base_w. Cameras: D405 on the gripper as `wrist` (480x270), D435i on the head as `head`
(424x240, upright).

## Run

```
uv sync
uv run pytest                                # joystick, pose, and robot backend (fake stretch_body)
uv run python -m teleop.run                  # keyboard stand-in, MuJoCo viewer
uv run python -m teleop.run --input quest    # needs the XRoboToolkit service + headset app
uv run python -m teleop.run --record         # cameras on; X records, X saves, Y discards
uv run python -m teleop.bench                # command-to-motion latency of the backend
uv run python -m teleop.probe                # Quest only, no robot: checks every sign pose mode relies on
```

First time with the headset (laptop, sim):

1. Quest: install `XRoboToolkit-Quest-1.0.1.apk` (`adb install`, developer mode on).
2. Laptop: run `~/xrobotoolkit/win/install.bat` once as admin (firewall rule), then `runService.bat`.
3. Headset and laptop on the same Wi-Fi; open the app on the Quest and connect to the laptop's IP.
4. `uv run python -m teleop.probe` and go through its six checks. A wrong sign gets fixed in
   `teleop/quest.py` (the one file that knows XRoboToolkit), not in the mappings.
5. Then `uv run python -m teleop.run --input quest` drives the sim.

Keyboard stand-in (keep the terminal focused): P = A (pause/resume), hold Left Shift = grip, WASD =
left stick, arrows = right stick, hold F = trigger, B = wrist mode, Tab = joystick/pose, X / Y =
record buttons, I/K J/L U/O Q/E = fake hand, Esc = quit.

## On the robot

From the laptop (robot on the lab Wi-Fi at 192.168.1.8):

```
ssh mrrl@192.168.1.8 mkdir -p stretch3-vr-teleop
scp -r ~/stretch3-vr-teleop/teleop ~/stretch3-vr-teleop/tools mrrl@192.168.1.8:~/stretch3-vr-teleop/
scp ~/xrobotoolkit/XRoboToolkit_PC_Service_1.0.0_ubuntu_22.04_amd64.deb \
    ~/xrobotoolkit/wheels/xrobotoolkit_sdk-1.1.0-cp310-abi3-manylinux_2_34_x86_64.whl mrrl@192.168.1.8:~/
```

(Only `teleop/` and `tools/` go over; the laptop's `.venv` is Windows-only.)

On the robot: `bash ~/stretch3-vr-teleop/tools/robot_setup.sh` once (Wi-Fi power save off for good,
XRoboToolkit service + SDK). Then for each session: `pm2 stop all` (Web Teleop holds the motors),
`stretch_robot_home.py` if not homed, and from `~/stretch3-vr-teleop`:

```
python3 -m teleop.bench --robot real                 # first: lift step latency, nothing else moves
python3 -m teleop.run --input quest --robot real            # press A to start
python3 -m teleop.run --input quest --robot real --record   # demos land in ~/stretch3-vr-teleop/episodes
```

Bring demos back and convert (LeRobot and torch live in a throwaway env, not the project's):

```
scp -r mrrl@192.168.1.8:~/stretch3-vr-teleop/episodes ~/stretch3-vr-teleop/
uv run --no-project --python 3.10 --with lerobot python tools/to_lerobot.py episodes --task "describe the task"
```

## Measured (sim, Windows laptop, 2026-11-20)

| | value |
|---|---|
| control loop rate | 22-26 Hz (target 30) |
| lift coast after the stick is released, grip held | 2 mm |
| lift coast after the grip is released | none (0.703 to 0.701 m) |
| arm, 2 s at full stick | 0.30 m commanded, 0.30 m reached |
| lift speed at full stick | 0.056 m/s (set 0.15; sim servo plus 0.1 m lead cap) |
| wrist yaw, 1.5 s at full stick | 0.5 rad of 1.5 commanded (0.5 rad lead cap) |

Pose mode, scripted hand in the sim (2026-11-21): engage moved nothing; hand up 0.10 m gave lift
+0.090 m; hand forward 0.10 m gave arm +0.100 m; twist 0.5 rad gave wrist yaw +0.485 rad.

Backend latency, `teleop.bench` in the sim (2026-11-21): lift step to 2 mm of motion, median 71 ms
(min 62, max 109, 10 trials). That is the sim's servo plus Python, not the robot. On the robot the
number also includes status lag: stretch_body refreshes lift/arm at 25 Hz, so up to ~40 ms of it.

Recording in the sim with both cameras on (2026-11-21): 5.2 s episode = 136 rows and 136 frames per
camera, loop 26.0 Hz (max gap 47 ms), 376 KB on disk. Paused, a held grip + stick moved nothing.
`to_lerobot.py` (lerobot 0.4.4) converted it in 37 s and `LeRobotDataset` loads it back: 1 episode,
136 frames, state (5,), action (7,), images head 424x240 and wrist 270x480. The loop ran at 26 Hz
but the dataset says 30 fps; the converter warns when that gap is over 10%.

Not measured yet: anything on the real Quest or the real robot.
