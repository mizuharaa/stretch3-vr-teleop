import json

import pytest

from tools.train import SMOLVLA_CAMERAS, build_argv, parse


def argv_for(*extra, preset="act"):
    return build_argv(preset, parse([preset, "--dataset", "data/x", "--repo-id", "local/x", *extra]))


def lerobot_args(argv):
    return argv[argv.index("lerobot-train") + 1:]


def flag(argv, key):
    """Value of --key=value, or None when absent."""
    vals = [a.split("=", 1)[1] for a in lerobot_args(argv) if a.split("=", 1)[0] == key]
    assert len(vals) <= 1, f"{key} given twice"
    return vals[0] if vals else None


@pytest.mark.parametrize("preset", ["act", "smolvla"])
def test_every_lerobot_arg_is_one_key_value_token(preset):
    args = lerobot_args(argv_for(preset=preset))
    assert args and all(a.startswith("--") and "=" in a for a in args)


@pytest.mark.parametrize("preset, pin", [("act", "lerobot==0.4.4"), ("smolvla", "lerobot[smolvla]==0.4.4")])
def test_throwaway_env_is_pinned_and_uses_cuda_torch(preset, pin):
    argv = argv_for(preset=preset)
    head = argv[:argv.index("lerobot-train")]
    assert head[:5] == ["uv", "run", "--no-project", "--python", "3.10"]
    assert head[head.index(pin) - 1] == "--with"
    assert "https://download.pytorch.org/whl/cu128" in head


@pytest.mark.parametrize("preset", ["act", "smolvla"])
def test_common_flags(preset):
    argv = argv_for("--name", "run1", preset=preset)
    assert flag(argv, "--dataset.repo_id") == "local/x"
    assert flag(argv, "--dataset.root") == "data/x"
    assert flag(argv, "--output_dir") == "data/train/run1"
    assert flag(argv, "--policy.device") == "cuda"
    assert flag(argv, "--policy.push_to_hub") == "false"
    assert flag(argv, "--wandb.enable") == "false"
    assert flag(argv, "--policy.use_amp") is None


def test_act_trains_from_scratch():
    argv = argv_for()
    assert flag(argv, "--policy.type") == "act" and flag(argv, "--policy.path") is None
    assert flag(argv, "--rename_map") is None and flag(argv, "--policy.empty_cameras") is None


def test_smolvla_finetunes_the_base_with_renamed_cameras():
    argv = argv_for(preset="smolvla")
    assert flag(argv, "--policy.path") == "lerobot/smolvla_base" and flag(argv, "--policy.type") is None
    assert json.loads(flag(argv, "--rename_map")) == {
        "observation.images.wrist": "observation.images.camera1",
        "observation.images.head": "observation.images.camera2",
    }
    assert SMOLVLA_CAMERAS == {"wrist": "camera1", "head": "camera2"}
    assert flag(argv, "--policy.empty_cameras") == "1"


@pytest.mark.parametrize("preset", ["act", "smolvla"])
def test_overrides(preset):
    argv = argv_for("--steps", "2", "--batch-size", "3", "--amp", "--device", "cpu", preset=preset)
    assert flag(argv, "--steps") == "2" and flag(argv, "--batch_size") == "3"
    assert flag(argv, "--policy.use_amp") == "true" and flag(argv, "--policy.device") == "cpu"


def test_smolvla_base_can_be_a_local_folder():
    # On Windows lerobot turns the hub id into lerobot\smolvla_base, which the hub rejects; a local copy avoids it.
    argv = argv_for("--policy-path", "data/smolvla_base", preset="smolvla")
    assert flag(argv, "--policy.path") == "data/smolvla_base"
    with pytest.raises(SystemExit):
        argv_for("--policy-path", "data/smolvla_base")
