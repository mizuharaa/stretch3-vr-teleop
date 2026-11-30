"""Record teleop demos: one folder per episode with data.npz plus one MP4 per camera.

Kept free of LeRobot and torch so it runs on the robot as-is; tools/to_lerobot.py converts later.
Frame i of every video belongs to row i of data.npz, because both are written once per tick.
"""

import shutil
import time
from pathlib import Path

import cv2
import numpy as np

from teleop.state import LIMITS

STATE_NAMES = list(LIMITS)  # measured joints: lift, arm, wrist_yaw, wrist_pitch, gripper
ACTION_NAMES = STATE_NAMES + ["base_v", "base_w"]  # commanded joint targets + base velocity


def state_row(now: dict[str, float]) -> list[float]:
    return [now[j] for j in STATE_NAMES]


def action_row(last: dict[str, float], now: dict[str, float], base: tuple[float, float]) -> list[float]:
    """What the operator asked for this tick; a joint with no target is holding where it is."""
    return [last.get(j, now[j]) for j in STATE_NAMES] + list(base)


class Recorder:
    def __init__(self, root: str, fps: float) -> None:
        self.root, self.fps = Path(root), fps
        self.dir: Path | None = None

    @property
    def on(self) -> bool:
        return self.dir is not None

    def start(self) -> None:
        stamp = time.strftime("%Y%m%d_%H%M%S") + f"_{int(time.time() * 1000) % 1000:03d}"
        self.dir = self.root / f"ep_{stamp}"
        self.dir.mkdir(parents=True)
        self.t, self.state, self.action = [], [], []
        self.videos: dict[str, cv2.VideoWriter] = {}
        self.frames: dict[str, np.ndarray] = {}

    def add(self, t: float, state: list[float], action: list[float], images: dict[str, np.ndarray]) -> None:
        """One tick. images are BGR uint8; a camera that skips a tick repeats its last frame."""
        self.t.append(t)
        self.state.append(state)
        self.action.append(action)
        self.frames.update(images)
        for name, img in self.frames.items():
            if name not in self.videos:
                h, w = img.shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                self.videos[name] = cv2.VideoWriter(str(self.dir / f"{name}.mp4"), fourcc, self.fps, (w, h))
            self.videos[name].write(img)

    def save(self) -> Path:
        d = self._close()
        np.savez(
            d / "data.npz",
            t=np.array(self.t),
            state=np.array(self.state, np.float32),
            action=np.array(self.action, np.float32),
            state_names=STATE_NAMES,
            action_names=ACTION_NAMES,
        )
        return d

    def discard(self) -> None:
        shutil.rmtree(self._close())

    def _close(self) -> Path:
        for v in self.videos.values():
            v.release()
        d, self.dir = self.dir, None
        return d
