import cv2
import numpy as np

from teleop.record import ACTION_NAMES, STATE_NAMES, Recorder, action_row, state_row

NOW = {"lift": 0.5, "arm": 0.1, "wrist_yaw": 0.0, "wrist_pitch": 0.0, "gripper": 0.2}
IMG = np.zeros((48, 64, 3), np.uint8)


def test_action_holds_joints_without_a_target():
    assert action_row({"lift": 0.6}, NOW, (0.1, 0.0)) == [0.6, 0.1, 0.0, 0.0, 0.2, 0.1, 0.0]
    assert len(state_row(NOW)) == len(STATE_NAMES)


def test_saved_episode_has_one_video_frame_per_row(tmp_path):
    rec = Recorder(str(tmp_path), 30)
    rec.start()
    for i in range(5):
        images = {"wrist": IMG, "head": IMG} if i != 2 else {"wrist": IMG}  # head drops a frame
        rec.add(i / 30, state_row(NOW), action_row({}, NOW, (0.0, 0.0)), images)
    d = rec.save()
    data = np.load(d / "data.npz")
    assert data["state"].shape == (5, len(STATE_NAMES)) and data["action"].shape == (5, len(ACTION_NAMES))
    for cam in ("wrist", "head"):
        assert int(cv2.VideoCapture(str(d / f"{cam}.mp4")).get(cv2.CAP_PROP_FRAME_COUNT)) == 5
    assert not rec.on


def test_discard_removes_the_episode(tmp_path):
    rec = Recorder(str(tmp_path), 30)
    rec.start()
    rec.add(0.0, state_row(NOW), action_row({}, NOW, (0.0, 0.0)), {"wrist": IMG})
    rec.discard()
    assert list(tmp_path.iterdir()) == []
