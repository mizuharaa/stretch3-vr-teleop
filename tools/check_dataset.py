"""Check a converted LeRobot dataset's meta/info.json against what teleop records.

  uv run python -m tools.check_dataset data/stretch3_demos [--fps 30] [--episodes episodes]

The dataset side is metadata only: no dataset frame is decoded (the LeRobot probe in docs/dataset.md
does that). With --episodes it does decode the source MP4s, through tools.episodes.load.
Runs in the project venv: json, tools.episodes (numpy + cv2) and teleop.record for the joint names.
"""

import argparse
import json
from pathlib import Path

from teleop.record import ACTION_NAMES, STATE_NAMES
from tools.episodes import load, resample_indices

CODEBASE_VERSION = "v3.0"  # what lerobot 0.4.4 writes (lerobot/datasets/lerobot_dataset.py)
CAMERAS = ("wrist", "head")


def check(info: dict, fps: int, expected: tuple[int, int] | None = None) -> list[str]:
    """One message per failure; empty means OK. expected = (episodes, frames) from the source episodes."""
    errors = []
    if info.get("codebase_version") != CODEBASE_VERSION:
        errors.append(f"codebase_version {info.get('codebase_version')!r} != {CODEBASE_VERSION!r}")
    if info.get("fps") != fps:
        errors.append(f"fps {info.get('fps')} != {fps}")
    feats = info.get("features", {})
    for key, names in (("observation.state", STATE_NAMES), ("action", ACTION_NAMES)):
        f = feats.get(key)
        if f is None:
            errors.append(f"{key} missing")
            continue
        if f.get("dtype") != "float32":
            errors.append(f"{key} dtype {f.get('dtype')!r} != 'float32'")
        if list(f.get("shape", [])) != [len(names)]:
            errors.append(f"{key} shape {f.get('shape')} != [{len(names)}]")
        if f.get("names") != names:
            errors.append(f"{key} names {f.get('names')} != {names}")
    for cam in CAMERAS:
        key = f"observation.images.{cam}"
        f = feats.get(key)
        if f is None:
            errors.append(f"{key} missing")
        elif f.get("dtype") != "video" or len(f.get("shape", [])) != 3 or f["shape"][2] != 3:
            errors.append(f"{key} must be a 3-channel video, got dtype {f.get('dtype')} shape {f.get('shape')}")
    for key in ("total_episodes", "total_frames"):
        if not info.get(key, 0) > 0:
            errors.append(f"{key} {info.get(key)} is not positive")
    if expected is not None:
        for key, want in zip(("total_episodes", "total_frames"), expected):
            if info.get(key) != want:
                errors.append(f"{key} {info.get(key)} != {want} from the episodes")
    return errors


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path, help="dataset root (holds meta/info.json)")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--episodes", type=Path, help="source episodes; totals must match their resampled counts")
    args = ap.parse_args()

    info = json.loads((args.root / "meta" / "info.json").read_text())
    expected = None
    if args.episodes:
        dirs = sorted(p for p in args.episodes.glob("ep_*") if (p / "data.npz").exists())
        expected = (len(dirs), sum(len(resample_indices(load(p)["t"], args.fps)) for p in dirs))
    errors = check(info, args.fps, expected)
    for e in errors:
        print(f"FAIL {e}")
    if errors:
        raise SystemExit(1)
    print(f"OK {args.root}: {CODEBASE_VERSION}, {info['fps']} fps, {info['total_episodes']} episodes, {info['total_frames']} frames")


if __name__ == "__main__":
    main()
