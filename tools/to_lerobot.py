"""Convert recorded episodes (teleop/record.py) into a LeRobot dataset for ACT / diffusion policy training.

Runs on the laptop in a throwaway env, so torch never lands in the robot's or the project's env:
  uv run --no-project --python 3.10 --with lerobot==0.4.4 python tools/to_lerobot.py episodes --task "pick up the cup"
Every episode in one run gets the same task text; run it once per task folder.

LeRobot stamps frame i at i/fps with one fps for the whole dataset, but the teleop loop runs below its
30 Hz target. So every episode is resampled onto an exact --fps grid by zero-order hold on the recorded
t (tools/episodes.py); state, action and both videos use the same row indices.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

from episodes import check_same, frames, load, measured_hz, resample_indices, select  # sibling file, run by path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("episodes", type=Path)
    ap.add_argument("--task", required=True, help="language instruction stored with every frame")
    ap.add_argument("--out", type=Path, default=Path("data/stretch3_demos"))
    ap.add_argument("--repo-id", default="local/stretch3_demos")
    ap.add_argument("--fps", type=int, default=30, help="output rate; episodes are resampled onto it")
    args = ap.parse_args()
    from lerobot.datasets.lerobot_dataset import LeRobotDataset  # here, so --help and imports work without it

    dirs = sorted(p for p in args.episodes.glob("ep_*") if (p / "data.npz").exists())
    if not dirs:
        raise SystemExit(f"no saved episodes in {args.episodes}")
    try:
        eps = [load(p) for p in dirs]
        check_same(eps)
        idxs = [resample_indices(ep["t"], args.fps) for ep in eps]
    except ValueError as e:
        raise SystemExit(f"not converted: {e}")

    first = eps[0]
    features = {
        "observation.state": {"dtype": "float32", "shape": (len(first["state_names"]),), "names": first["state_names"]},
        "action": {"dtype": "float32", "shape": (len(first["action_names"]),), "names": first["action_names"]},
    }
    for cam in first["cameras"]:
        features[f"observation.images.{cam}"] = {"dtype": "video", "shape": first["shapes"][cam], "names": ["height", "width", "channels"]}

    ds = LeRobotDataset.create(args.repo_id, args.fps, features=features, root=args.out, robot_type="stretch3", use_videos=True)
    for ep, idx in zip(eps, idxs):
        videos = {cam: select(frames(ep["dir"] / f"{cam}.mp4"), idx) for cam in ep["cameras"]}
        for i in idx:
            frame = {"observation.state": ep["state"][i], "action": ep["action"][i], "task": args.task}
            for cam, picked in videos.items():
                frame[f"observation.images.{cam}"] = cv2.cvtColor(next(picked), cv2.COLOR_BGR2RGB)
            ds.add_frame(frame)
        ds.save_episode()
        used = len(np.unique(idx))
        print(f"{ep['dir'].name}: measured {measured_hz(ep['t']):.1f} Hz, rows in {len(ep['t'])}, frames out {len(idx)},"
              f" rows repeated {len(idx) - used}, rows dropped {len(ep['t']) - used}")
    ds.finalize()
    print(f"wrote {len(eps)} episodes at {args.fps} fps to {args.out}")


if __name__ == "__main__":
    main()
