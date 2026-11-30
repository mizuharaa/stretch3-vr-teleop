"""Convert recorded episodes (teleop/record.py) into a LeRobot dataset for ACT / diffusion policy training.

Runs on the laptop in a throwaway env, so torch never lands in the robot's or the project's env:
  uv run --no-project --python 3.10 --with lerobot python tools/to_lerobot.py episodes --task "pick up the cup"
Every episode in one run gets the same task text; run it once per task folder.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset


def rgb_frames(path: Path):
    cap = cv2.VideoCapture(str(path))
    while True:
        ok, bgr = cap.read()
        if not ok:
            return
        yield cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("episodes", type=Path)
    ap.add_argument("--task", required=True, help="language instruction stored with every frame")
    ap.add_argument("--out", type=Path, default=Path("data/stretch3_demos"))
    ap.add_argument("--repo-id", default="local/stretch3_demos")
    ap.add_argument("--fps", type=int, default=30, help="teleop.run RATE_HZ")
    args = ap.parse_args()

    eps = sorted(p for p in args.episodes.glob("ep_*") if (p / "data.npz").exists())
    if not eps:
        raise SystemExit(f"no saved episodes in {args.episodes}")
    first = np.load(eps[0] / "data.npz")
    cams = sorted(p.stem for p in eps[0].glob("*.mp4"))
    features = {
        "observation.state": {"dtype": "float32", "shape": (len(first["state_names"]),), "names": list(map(str, first["state_names"]))},
        "action": {"dtype": "float32", "shape": (len(first["action_names"]),), "names": list(map(str, first["action_names"]))},
    }
    for cam in cams:
        h, w = next(rgb_frames(eps[0] / f"{cam}.mp4")).shape[:2]
        features[f"observation.images.{cam}"] = {"dtype": "video", "shape": (h, w, 3), "names": ["height", "width", "channels"]}

    ds = LeRobotDataset.create(args.repo_id, args.fps, features=features, root=args.out, robot_type="stretch3", use_videos=True)
    for ep in eps:
        d = np.load(ep / "data.npz")
        videos = {cam: rgb_frames(ep / f"{cam}.mp4") for cam in cams}
        for i in range(len(d["state"])):
            frame = {"observation.state": d["state"][i], "action": d["action"][i], "task": args.task}
            for cam, frames in videos.items():
                frame[f"observation.images.{cam}"] = next(frames)  # frame i belongs to row i
            ds.add_frame(frame)
        ds.save_episode()
        # LeRobot stamps frame i at i/fps; if the loop ran slower, playback and policy timing run fast.
        rate = (len(d["t"]) - 1) / (d["t"][-1] - d["t"][0])
        warn = "  <-- off by >10% from --fps" if abs(rate - args.fps) > 0.1 * args.fps else ""
        print(f"{ep.name}: {len(d['state'])} frames, recorded at {rate:.1f} Hz{warn}")
    ds.finalize()
    print(f"wrote {len(eps)} episodes to {args.out}")


if __name__ == "__main__":
    main()
