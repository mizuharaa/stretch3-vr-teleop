"""Train ACT (the baseline) or fine-tune SmolVLA on a converted dataset with the stock lerobot-train CLI.

This file only builds the command line; lerobot 0.4.4 owns the training loop. lerobot and torch run in a
throwaway uv env with CUDA torch from the PyTorch index (PyPI's Windows torch wheels are CPU-only):
  uv run python -m tools.train act --dataset data/stretch3_demos --repo-id local/stretch3_demos --dry-run
"""

import argparse
import json
import shlex
import subprocess

LEROBOT = "0.4.4"
# cu128 builds carry the RTX 50xx (Blackwell) kernels; torch 2.7.0 is pinned so uv reuses the cached wheels.
CUDA_TORCH = ["--index", "https://download.pytorch.org/whl/cu128", "--index-strategy", "unsafe-best-match",
              "--with", "torch==2.7.0", "--with", "torchvision==0.22.0"]

# smolvla_base was pretrained on camera1..camera3. The async-inference client must advertise these same
# names, because the policy server looks cameras up before any rename.
SMOLVLA_CAMERAS = {"wrist": "camera1", "head": "camera2"}

PRESETS = {
    "act": {"lerobot": f"lerobot=={LEROBOT}", "args": ["--policy.type=act"]},
    "smolvla": {
        "lerobot": f"lerobot[smolvla]=={LEROBOT}",
        "args": [
            "--policy.path=lerobot/smolvla_base",
            "--rename_map=" + json.dumps({f"observation.images.{k}": f"observation.images.{v}" for k, v in SMOLVLA_CAMERAS.items()}),
            "--policy.empty_cameras=1",  # camera3 has no source; feed it as a masked blank image
        ],
    },
}


def parse(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("preset", choices=PRESETS)
    ap.add_argument("--dataset", required=True, help="dataset root written by tools/to_lerobot.py")
    ap.add_argument("--repo-id", required=True, help="the --repo-id the dataset was converted with")
    ap.add_argument("--steps", type=int, default=100_000, help="lerobot's default")
    ap.add_argument("--batch-size", type=int, default=8, help="lerobot's default; lower it first on a 12 GB GPU")
    ap.add_argument("--name", help="run folder under data/train (default: the preset name)")
    ap.add_argument("--amp", action="store_true", help="mixed precision, the second 12 GB fallback")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dry-run", action="store_true", help="print the command instead of running it")
    ap.add_argument("--policy-path", help="smolvla only: a local copy of smolvla_base (needed on Windows, see docs)")
    args = ap.parse_args(argv)
    if args.policy_path and args.preset != "smolvla":
        ap.error("--policy-path is for smolvla; act trains from scratch")
    return args


def build_argv(preset: str, args: argparse.Namespace) -> list[str]:
    # lerobot's parser only reads --key=value as one token; '--key value' is silently ignored.
    p = PRESETS[preset]
    argv = ["uv", "run", "--no-project", "--python", "3.10", *CUDA_TORCH, "--with", p["lerobot"], "lerobot-train",
            *(f"--policy.path={args.policy_path}" if a.startswith("--policy.path=") and args.policy_path else a
              for a in p["args"]),
            f"--dataset.repo_id={args.repo_id}",
            f"--dataset.root={args.dataset}",
            f"--output_dir=data/train/{args.name or preset}",
            f"--policy.device={args.device}",
            "--policy.push_to_hub=false",
            "--wandb.enable=false",
            f"--steps={args.steps}",
            f"--batch_size={args.batch_size}"]
    if args.amp:
        argv.append("--policy.use_amp=true")
    return argv


def main(argv=None) -> None:
    args = parse(argv)
    cmd = build_argv(args.preset, args)
    if args.dry_run:
        print(shlex.join(cmd))
        return
    raise SystemExit(subprocess.run(cmd).returncode)


if __name__ == "__main__":
    main()
