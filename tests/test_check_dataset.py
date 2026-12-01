import copy
import json
from pathlib import Path

import pytest

from tools.check_dataset import check

INFO = json.loads((Path(__file__).parent / "fixtures" / "dataset_info.json").read_text())  # from a real conversion


def broken(edit):
    info = copy.deepcopy(INFO)
    edit(info)
    return info


def test_fixture_passes():
    assert check(INFO, 30) == []
    assert check(INFO, 30, expected=(INFO["total_episodes"], INFO["total_frames"])) == []


@pytest.mark.parametrize(
    "edit, match",
    [
        (lambda i: i.update(codebase_version="v2.1"), "codebase_version"),
        (lambda i: i["features"]["observation.state"].update(shape=[6]), "observation.state shape"),
        (lambda i: i["features"]["action"]["names"].reverse(), "action names"),
        (lambda i: i["features"]["action"].update(dtype="string"), "action dtype"),
        (lambda i: i["features"].pop("observation.images.head"), "observation.images.head missing"),
        (lambda i: i["features"]["observation.images.wrist"].update(shape=[270, 480, 1]), "observation.images.wrist"),
        (lambda i: i.update(total_frames=0), "total_frames"),
    ],
)
def test_each_fault_has_its_own_message(edit, match):
    errors = check(broken(edit), 30)
    assert len(errors) == 1 and match in errors[0], errors


def test_wrong_fps_fails():
    errors = check(INFO, 25)
    assert len(errors) == 1 and "fps" in errors[0]


def test_totals_must_match_the_episodes():
    errors = check(INFO, 30, expected=(3, INFO["total_frames"] + 1))
    assert len(errors) == 2 and "total_episodes" in errors[0] and "total_frames" in errors[1]
