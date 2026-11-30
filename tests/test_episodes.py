import math

import numpy as np
import pytest

from teleop.record import Recorder, action_row, state_row
from tools.episodes import check_same, frames, load, measured_hz, resample_indices, select

NOW = {"lift": 0.5, "arm": 0.1, "wrist_yaw": 0.0, "wrist_pitch": 0.0, "gripper": 0.2}
IMG = np.zeros((48, 64, 3), np.uint8)


def make_ep(root, t, cams=("wrist", "head"), now=NOW):
    rec = Recorder(str(root), 30)
    rec.start()
    for ti in t:
        rec.add(ti, state_row(now), action_row({}, now, (0.0, 0.0)), {c: IMG for c in cams})
    return rec.save()


def resave(ep, **arrays):
    d = dict(np.load(ep / "data.npz"))
    d.update(arrays)
    np.savez(ep / "data.npz", **d)


def test_load_returns_arrays_names_and_cameras(tmp_path):
    ep = load(make_ep(tmp_path, [i / 30 for i in range(4)]))
    assert ep["state"].shape == (4, 5) and ep["action"].shape == (4, 7) and len(ep["t"]) == 4
    assert ep["state_names"][0] == "lift" and ep["action_names"][-1] == "base_w"
    assert ep["cameras"] == ["head", "wrist"] and ep["shapes"]["wrist"] == (48, 64, 3)


@pytest.mark.parametrize(
    "t, match",
    [
        ([0.0], "at least 2 rows"),
        ([0.0, 0.1, 0.1, 0.2], "strictly increasing"),
        ([0.0, float("nan"), 0.2], "t must be finite"),
    ],
)
def test_load_rejects_bad_timestamps(tmp_path, t, match):
    with pytest.raises(ValueError, match=match):
        load(make_ep(tmp_path, t))


def test_load_rejects_column_shaped_t(tmp_path):
    ep = make_ep(tmp_path, [0.0, 0.1, 0.2])
    resave(ep, t=np.array([[0.2], [0.1], [0.0]]))  # np.diff of an (N, 1) array is empty, so order went unchecked
    with pytest.raises(ValueError, match="t shape"):
        load(ep)


def test_load_rejects_wrong_shapes(tmp_path):
    ep = make_ep(tmp_path, [0.0, 0.1, 0.2])
    resave(ep, state=np.zeros((3, 4), np.float32))
    with pytest.raises(ValueError, match="state shape"):
        load(ep)
    resave(ep, state=np.zeros((3, 5), np.float32), action=np.zeros((2, 7), np.float32))
    with pytest.raises(ValueError, match="action shape"):
        load(ep)


def test_load_rejects_non_finite_values(tmp_path):
    ep = make_ep(tmp_path, [0.0, 0.1, 0.2], now={**NOW, "arm": math.inf})
    with pytest.raises(ValueError, match="non-finite"):
        load(ep)


def test_load_counts_decoded_frames_against_rows(tmp_path):
    ep = make_ep(tmp_path, [0.0, 0.1, 0.2, 0.3])
    d = np.load(ep / "data.npz")
    resave(ep, t=d["t"][:3], state=d["state"][:3], action=d["action"][:3])
    with pytest.raises(ValueError, match="4 frames for 3 rows"):
        load(ep)


def test_check_same_names_the_odd_episode(tmp_path):
    a = load(make_ep(tmp_path / "a", [0.0, 0.1]))
    b = load(make_ep(tmp_path / "b", [0.0, 0.1], cams=("wrist",)))
    check_same([a, a])
    with pytest.raises(ValueError, match=f"{b['dir'].name}: cameras"):
        check_same([a, b])


def test_exact_rate_gives_identity_indices():
    t = np.arange(90) / 30
    assert resample_indices(t, 30).tolist() == list(range(90))


def test_slow_rate_holds_the_latest_past_row():
    t = np.arange(80) / 26
    idx = resample_indices(t, 30)
    assert len(idx) == math.floor(t[-1] * 30) + 1
    assert np.all(np.diff(idx) >= 0)
    assert np.all(t[idx] <= np.arange(len(idx)) / 30 + 1e-9)  # never from the future
    assert idx[-1] == 79 or t[idx[-1] + 1] > (len(idx) - 1) / 30  # and the latest one


def test_irregular_gap_repeats_rows():
    t = np.array([0, 1, 2, 5, 6]) / 30
    assert resample_indices(t, 30).tolist() == [0, 1, 2, 2, 2, 3, 4]


def test_absolute_monotonic_time_matches_relative():
    t = np.arange(80) / 26
    assert resample_indices(t + 123456.789, 30).tolist() == resample_indices(t, 30).tolist()
    assert resample_indices(np.arange(90) / 30 + 98765.4321, 30).tolist() == list(range(90))


def test_fps_must_be_positive():
    with pytest.raises(ValueError, match="fps must be positive"):
        resample_indices(np.arange(3) / 30, 0)


def test_measured_hz():
    assert measured_hz(np.arange(27) / 26) == pytest.approx(26)


def test_select_follows_non_decreasing_indices():
    assert list(select(iter("abcde"), [0, 1, 1, 3, 4])) == ["a", "b", "b", "d", "e"]


def test_resampled_frames_stay_with_their_rows(tmp_path):
    """What the converter does per camera: frame k of the output is the frame of row idx[k], through a real MP4."""
    rec = Recorder(str(tmp_path), 30)
    rec.start()
    t = np.cumsum([0.0] + [1 / 26, 1 / 40, 1 / 20, 1 / 26, 1 / 15, 1 / 26, 1 / 30, 1 / 26, 1 / 22])  # slow and fast ticks
    for i, ti in enumerate(t):
        rec.add(ti, state_row({**NOW, "lift": float(i)}), action_row({}, NOW, (0.0, 0.0)), {"wrist": np.full((48, 64, 3), 20 * i, np.uint8)})
    ep = load(rec.save())
    idx = resample_indices(ep["t"], 30)
    assert len(set(idx)) < len(idx) and len(set(idx)) < len(t)  # some rows repeated and some dropped
    picked = list(select(frames(ep["dir"] / "wrist.mp4"), idx))
    assert [round(f.mean() / 20) for f in picked] == [int(ep["state"][i, 0]) for i in idx]
