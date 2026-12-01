from collections import Counter

import pytest

from tools.pilot import TLX, main, raw_tlx, schedule, score_file, sus


def orders(rows):
    return Counter(order for _, order in rows)


def test_twelve_participants_get_six_of_each_order():
    rows = schedule(12, ["vr", "web"], 0)
    assert [p for p, _ in rows] == [f"P{i:02d}" for i in range(1, 13)]
    assert orders(rows) == {("vr", "web"): 6, ("web", "vr"): 6}


def test_odd_count_differs_by_one():
    assert sorted(orders(schedule(11, ["vr", "web"], 0)).values()) == [5, 6]


def test_every_row_has_each_condition_once():
    assert all(sorted(o) == ["vr", "web"] for _, o in schedule(12, ["vr", "web"], 3))


def test_seed_fixes_the_assignment():
    assert schedule(12, ["vr", "web"], 0) == schedule(12, ["vr", "web"], 0)
    assert schedule(12, ["vr", "web"], 0) != schedule(12, ["vr", "web"], 1)


@pytest.mark.parametrize("conds", [["vr", "web", "pad"], ["vr"], ["vr", "vr"]])
def test_anything_but_two_distinct_conditions_is_rejected(conds):
    with pytest.raises(ValueError, match="later work"):
        schedule(12, conds, 0)


def test_sus_scoring():
    assert sus([3] * 10) == 50.0
    assert sus([5, 1] * 5) == 100.0
    assert sus([1, 5] * 5) == 0.0
    assert sus([4, 2, 4, 2, 4, 2, 4, 2, 4, 2]) == 75.0  # (3 + 3) * 5 * 2.5
    for bad in ([3] * 9 + [6], [3] * 9 + [0], [3] * 9 + [2.5], [3] * 9):
        with pytest.raises(ValueError):
            sus(bad)


def test_raw_tlx_is_the_unweighted_mean():
    assert raw_tlx([10, 20, 30, 40, 50, 60]) == 35.0
    assert raw_tlx([0] * 6) == 0.0 and raw_tlx([100] * 6) == 100.0
    for bad in ([10] * 5 + [101], [10] * 5 + [-1], [10] * 5):
        with pytest.raises(ValueError):
            raw_tlx(bad)


def test_score_files_match_hand_computed_values(tmp_path, capsys):
    p = tmp_path / "sus.csv"
    p.write_text("participant,condition," + ",".join(f"q{i}" for i in range(1, 11)) + "\n"
                 "P01,vr,4,2,4,2,4,2,4,2,4,2\n"
                 "P01,web,3,3,3,3,3,3,3,3,3,3\n")
    assert score_file(p, "sus") == [("P01", "vr", 75.0), ("P01", "web", 50.0)]
    t = tmp_path / "tlx.csv"
    t.write_text("participant,condition," + ",".join(TLX) + "\nP02,web,10,20,30,40,50,60\n")
    main(["tlx", str(t)])
    assert capsys.readouterr().out.strip().splitlines()[-1].split(",") == ["P02", "web", "35.0"]


def test_bad_score_row_names_the_line(tmp_path):
    p = tmp_path / "tlx.csv"
    p.write_text("participant,condition," + ",".join(TLX) + "\nP01,vr,1,2,3,4,5,6\nP02,vr,1,2,3,4,5,999\n")
    with pytest.raises(ValueError, match="line 3"):
        score_file(p, "tlx")
    p.write_text("participant,condition,mental\nP01,vr,1\n")
    with pytest.raises(ValueError, match="missing columns"):
        score_file(p, "tlx")
