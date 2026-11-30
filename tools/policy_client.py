"""Run a policy served by LeRobot's async policy server on our sim, a fake, or (gated) the real robot.

LeRobot has no Stretch, so this wraps our backend contract (positions, images, send, stop) in a LeRobot
Robot and runs LeRobot's stock RobotClient on it. Throwaway env, never the project's (docs/policy-client.md):

    uv run --no-project --python 3.10 --with "lerobot[async]==0.4.4" python -m tools.policy_client \
        --robot fake --server localhost:8080 --policy-type act --checkpoint <path or hub id>
"""

import argparse
import os
import signal
import threading
import time
from pathlib import Path

import numpy as np
from lerobot.robots import Robot, RobotConfig

from teleop.policy import ACTION_KEYS, OBS_KEYS, SIM_GONE, act, observation, open_backend, park
from teleop.state import LIMITS

SIZES = {"wrist": (270, 480), "head": (240, 424)}  # (h, w): Web Teleop's sizes, used by the sim and cameras.py


class FakeBackend:
    """Constant mid-range pose and black frames at the sim's sizes; counts what it is sent."""

    def __init__(self) -> None:
        self.sent, self.stops = [], 0

    def positions(self) -> dict[str, float]:
        return {j: (lo + hi) / 2 for j, (lo, hi) in LIMITS.items()}

    def images(self) -> dict:
        return {name: np.zeros((h, w, 3), np.uint8) for name, (h, w) in SIZES.items()}

    def send(self, cmd) -> None:
        self.sent.append(cmd)

    def stop(self) -> None:
        self.stops += 1
        bases = sorted({(c.base_v, c.base_w) for c in self.sent})
        print(f"fake backend: stop() call {self.stops}, {len(self.sent)} commands sent, base commands {bases}")


def make(kind: str):
    if kind == "fake":
        return FakeBackend()
    if kind == "sim":
        from teleop.sim import SimRobot

        return SimRobot(headless=True, cameras=True)
    from teleop.robot import RealRobot  # starts the hardware: only reached through open_backend's gate

    return RealRobot(cameras=True)


class Stretch(Robot):
    """Our backend as a LeRobot Robot. connect() builds it through open_backend; nothing is built before."""

    name = "stretch"
    config_class = RobotConfig

    def __init__(self, kind: str, cameras: dict[str, str]) -> None:
        self.config = RobotConfig(id=kind, calibration_dir=Path("."))  # nothing to calibrate
        super().__init__(self.config)
        self.kind, self.cameras = kind, cameras
        self.backend = None
        self.prev: dict[str, float] | None = None
        self.last: float | None = None

    @property
    def observation_features(self) -> dict:
        return {k: float for k in OBS_KEYS} | {self.cameras.get(n, n): (h, w, 3) for n, (h, w) in SIZES.items()}

    @property
    def action_features(self) -> dict:
        return {k: float for k in ACTION_KEYS}  # tensor index i -> i-th key, so this order is the trained one

    @property
    def is_connected(self) -> bool:
        return self.backend is not None

    @property
    def is_calibrated(self) -> bool:
        return True

    def calibrate(self) -> None:
        pass

    def configure(self) -> None:
        pass

    def connect(self, calibrate: bool = True) -> None:
        self.backend = open_backend(self.kind, lambda: make(self.kind))

    def get_observation(self) -> dict:
        return observation(self.backend.positions(), self.backend.images(), self.cameras)

    def send_action(self, action: dict) -> dict:
        t = time.monotonic()  # the adapter's own clock: chunk age is not visible through the stock client
        dt, self.last = (None if self.last is None else t - self.last), t
        try:
            self.prev = act(self.backend, self.kind, action, self.prev, dt)
        except SystemExit:
            self.backend = None  # act already called stop(); don't stop twice
            raise
        return action

    def disconnect(self) -> None:
        """Park the backend. Idempotent, and a no-op when connect never ran."""
        backend, self.backend = self.backend, None
        if backend is not None:
            park(backend, self.kind)


def interrupt(*_) -> None:
    raise KeyboardInterrupt


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--robot", choices=["sim", "real", "fake"], default="sim")
    p.add_argument("--server", default="localhost:8080")
    p.add_argument("--policy-type", default="act")
    p.add_argument("--checkpoint", required=True, help="resolved by the server: hub id or a path on the server")
    p.add_argument("--task", default="")
    p.add_argument("--actions-per-chunk", type=int, default=50)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--policy-device", default="cuda")
    p.add_argument("--cameras", nargs="*", default=[], help="rename to the checkpoint's names: wrist=camera1 head=camera2")
    args = p.parse_args()

    # LeRobot's async classes create logs/ in the cwd when imported: keep it under data/.
    os.makedirs("data/async", exist_ok=True)
    os.chdir("data/async")
    from lerobot.async_inference import robot_client
    from lerobot.async_inference.configs import RobotClientConfig

    robot = Stretch(args.robot, dict(c.split("=", 1) for c in args.cameras))
    # ponytail: no Stretch in lerobot/robots, so hand RobotClient our instance instead of a config lookup.
    robot_client.make_robot_from_config = lambda _config: robot
    client = None
    try:
        client = robot_client.RobotClient(
            RobotClientConfig(
                policy_type=args.policy_type,
                pretrained_name_or_path=args.checkpoint,
                robot=robot.config,
                actions_per_chunk=args.actions_per_chunk,
                task=args.task,
                server_address=args.server,
                policy_device=args.policy_device,
                fps=args.fps,
            )
        )
        # stretch_mujoco (like stretch_body) takes Ctrl-C and SIGTERM for itself when the backend starts. Take them
        # back so every stop runs our finally: Ctrl-C, SIGTERM and Windows' Ctrl-Break all end in backend.stop().
        signal.signal(signal.SIGINT, signal.default_int_handler)
        for sig in (signal.SIGTERM, getattr(signal, "SIGBREAK", None)):
            if sig is not None:
                signal.signal(sig, interrupt)
        if not client.start():
            raise SystemExit(f"no policy server at {args.server}")
        threading.Thread(target=client.receive_actions, daemon=True).start()
        client.control_loop(task=args.task)
    except KeyboardInterrupt:
        print("interrupted: parking")
    except SIM_GONE as e:  # the sim's own process took the Ctrl-C first and shut down mid-loop
        if args.robot != "sim":
            raise
        print(f"sim shut itself down: parking ({e!r})")
    finally:
        try:
            robot.disconnect()  # first, and also when RobotClient() raised after connect()
        finally:
            if client is not None:
                client.stop()  # closes the gRPC channel even if parking raised


if __name__ == "__main__":
    main()
