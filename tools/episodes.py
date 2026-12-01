"""Load, validate and resample recorded episodes (teleop/record.py layout).

numpy + cv2 only, no teleop import: tools/to_lerobot.py imports this by path from a throwaway env
that has lerobot but not this project.
"""

from pathlib import Path

import cv2
import numpy as np

EPS = 1e-6  # s; absorbs float error from subtracting a large monotonic t[0], far below one tick


def frames(path: Path):
    """BGR frames of one video, decoded in order."""
    cap = cv2.VideoCapture(str(path))
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                return
            yield bgr
    finally:
        cap.release()


def load(ep_dir: Path) -> dict:
    """One episode as {dir, t, state, action, state_names, action_names, cameras, shapes}.

    Raises ValueError naming the episode when the rows or videos cannot be trusted.
    Frames are counted by decoding, because container metadata can disagree with what decodes.
    """
    ep_dir = Path(ep_dir)
    d = np.load(ep_dir / "data.npz")
    t, state, action = d["t"], d["state"], d["action"]
    state_names, action_names = list(map(str, d["state_names"])), list(map(str, d["action_names"]))

    def bad(msg: str) -> ValueError:
        return ValueError(f"{ep_dir.name}: {msg}")

    n = len(t)
    if t.shape != (n,):
        raise bad(f"t shape {t.shape} != ({n},)")
    if n < 2:
        raise bad(f"need at least 2 rows, got {n}")
    if not np.all(np.isfinite(t)):
        raise bad("t must be finite")
    if not np.all(np.diff(t) > 0):
        raise bad("t must be strictly increasing")
    for key, arr, names in (("state", state, state_names), ("action", action, action_names)):
        if arr.shape != (n, len(names)):
            raise bad(f"{key} shape {arr.shape} != ({n}, {len(names)}) from t and {key}_names")
        if not np.all(np.isfinite(arr)):
            raise bad(f"non-finite values in {key}")

    cameras, shapes = sorted(p.stem for p in ep_dir.glob("*.mp4")), {}
    for cam in cameras:
        count = 0
        for f in frames(ep_dir / f"{cam}.mp4"):
            shapes.setdefault(cam, f.shape)
            count += 1
        if count != n:
            raise bad(f"{cam}.mp4 has {count} frames for {n} rows")
    return dict(dir=ep_dir, t=t, state=state, action=action, state_names=state_names,
                action_names=action_names, cameras=cameras, shapes=shapes)


def check_same(episodes: list[dict]) -> None:
    """Names, cameras and frame shapes must match the first episode; LeRobot has one schema per dataset."""
    first = episodes[0]
    for ep in episodes[1:]:
        for key in ("state_names", "action_names", "cameras", "shapes"):
            if ep[key] != first[key]:
                raise ValueError(f"{ep['dir'].name}: {key} {ep[key]} differ from {first[key]} in {first['dir'].name}")


def measured_hz(t: np.ndarray) -> float:
    return (len(t) - 1) / (t[-1] - t[0])


def resample_indices(t: np.ndarray, fps: float) -> np.ndarray:
    """Zero-order hold onto a fixed grid: output tick k (at t[0] + k/fps) takes the latest row at or before it.

    The same indices pick state, action and video frames, so row i and frame i stay together.
    Rows are repeated where the loop ran slow and dropped where it ran fast.
    """
    if fps <= 0:
        raise ValueError(f"fps must be positive, got {fps}")
    rel = t - t[0]
    ticks = np.arange(int(np.floor((rel[-1] + EPS) * fps)) + 1) / fps
    return np.searchsorted(rel, ticks + EPS, side="right") - 1


def select(frames_iter, idx):
    """Yield frames_iter[i] for each i in idx (non-decreasing) while decoding each frame once."""
    pos, cur = -1, None
    for i in idx:
        while pos < i:
            cur, pos = next(frames_iter), pos + 1
        yield cur
