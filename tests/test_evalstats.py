import json

import pytest

from tools.evalstats import compare, main, mmrv, pearson, read_trials, wilson


def trial(policy, task, env, success, i=0):
    return {"task": task, "policy": policy, "env": env, "trial": i, "seed": None,
            "success": success, "duration_s": 1.0, "note": ""}


def runs(policy, task, env, k, n):
    return [trial(policy, task, env, i < k, i) for i in range(n)]


def write_log(path, trials):
    path.write_text("".join(json.dumps(t) + "\n" for t in trials))
    return path


def test_wilson_matches_known_interval():
    lo, hi = wilson(47, 60)
    assert (round(lo, 3), round(hi, 3)) == (0.664, 0.869)


def test_wilson_edges():
    assert wilson(0, 20)[0] == pytest.approx(0.0, abs=1e-12)
    assert wilson(20, 20)[1] == pytest.approx(1.0, abs=1e-12)
    with pytest.raises(ValueError):
        wilson(0, 0)


def test_read_trials_rejects_a_bad_line(tmp_path):
    log = tmp_path / "t.jsonl"
    log.write_text(json.dumps(trial("act", "fetch", "real", True)) + "\n\n"
                   + json.dumps(trial("act", "fetch", "lab", True)) + "\n")
    with pytest.raises(ValueError, match="t.jsonl:3"):
        read_trials([log])
    log.write_text(json.dumps(trial("act", "fetch", "real", "yes")) + "\n")
    with pytest.raises(ValueError, match="success"):
        read_trials([log])
    log.write_text('{"task": "fetch",\n')
    with pytest.raises(ValueError, match="t.jsonl:1"):
        read_trials([log])


def test_read_trials_expands_a_glob_pattern(tmp_path):
    # PowerShell passes data/eval/*.jsonl through unexpanded.
    write_log(tmp_path / "a.jsonl", runs("act", "fetch", "sim", 1, 2))
    write_log(tmp_path / "b.jsonl", runs("act", "fetch", "real", 1, 3))
    assert len(read_trials([str(tmp_path / "*.jsonl")])) == 5


def test_read_trials_reads_a_file_once_when_inputs_overlap(tmp_path):
    # A glob plus a file it already matches would count those trials twice and narrow the interval.
    write_log(tmp_path / "a.jsonl", runs("act", "fetch", "sim", 1, 2))
    write_log(tmp_path / "b.jsonl", runs("act", "fetch", "real", 1, 3))
    assert len(read_trials([str(tmp_path / "*.jsonl"), tmp_path / "a.jsonl", f"{tmp_path}/b.jsonl"])) == 5


def test_summarize_prints_counts_and_interval(tmp_path, capsys):
    log = write_log(tmp_path / "t.jsonl", runs("act", "fetch", "sim", 3, 4) + runs("act", "fetch", "real", 1, 2))
    main(["summarize", str(log)])
    out = capsys.readouterr().out
    lo, hi = wilson(3, 4)
    assert f"act  fetch  sim  3  4  0.750  [{lo:.3f}, {hi:.3f}]" in out
    assert "act  fetch  real  1  2  0.500" in out


def test_pearson_is_one_on_identical_rates_and_refuses_constants():
    assert pearson([0.1, 0.5, 0.9], [0.1, 0.5, 0.9]) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="equal"):
        pearson([0.5, 0.5, 0.5], [0.1, 0.5, 0.9])
    with pytest.raises(ValueError, match="equal"):
        pearson([0.1, 0.5, 0.9], [0.3, 0.3, 0.3])


def test_mmrv():
    assert mmrv(real=[0.2, 0.5, 0.8], sim=[0.1, 0.4, 0.9]) == 0
    assert mmrv(real=[0.2, 0.5, 0.8], sim=[0.3, 0.9, 0.6]) == pytest.approx(0.2)


def three_policies(task, sim, real, n=10):
    out = []
    for p, s, r in zip(("a", "b", "c"), sim, real):
        out += runs(p, task, "sim", s, n) + runs(p, task, "real", r, n)
    return out


def test_compare_refuses_fewer_than_three_policies():
    trials = [t for t in three_policies("fetch", (2, 5, 8), (1, 4, 9)) if t["policy"] != "c"]
    with pytest.raises(ValueError, match="3 policies"):
        compare(trials)


def test_compare_equal_weights_tasks_not_trials():
    few = three_policies("fetch", (1, 2, 3), (1, 2, 3), n=4) + three_policies("drawer", (4, 4, 4), (0, 2, 4), n=4)
    many = three_policies("fetch", (5, 10, 15), (5, 10, 15), n=20) + three_policies("drawer", (4, 4, 4), (0, 2, 4), n=4)
    assert compare(few) == compare(many)
    tasks, policies, sim, real = compare(few)
    assert tasks == ["drawer", "fetch"] and policies == ["a", "b", "c"]
    assert sim[0] == pytest.approx((1 / 4 + 1) / 2)  # mean of task rates, not pooled 5/8


def test_compare_leaves_out_a_task_missing_in_one_env():
    trials = three_policies("fetch", (2, 5, 8), (1, 4, 9)) + [t for t in three_policies("drawer", (1, 1, 1), (1, 1, 1)) if t["env"] == "sim"]
    tasks, _, sim, _ = compare(trials)
    assert tasks == ["fetch"] and sim == [0.2, 0.5, 0.8]
    assert compare(trials, task="fetch")[0] == ["fetch"]
    with pytest.raises(ValueError, match="no task"):
        compare(trials, task="drawer")


def test_simreal_prints_tasks_r_and_mmrv(tmp_path, capsys):
    log = write_log(tmp_path / "t.jsonl", three_policies("fetch", (2, 5, 8), (2, 5, 8)))
    main(["simreal", str(log)])
    out = capsys.readouterr().out
    assert "tasks: fetch" in out and "r = 1.000" in out and "MMRV = 0.000" in out


def test_simreal_still_prints_mmrv_when_rates_are_constant(tmp_path, capsys):
    log = write_log(tmp_path / "t.jsonl", three_policies("fetch", (2, 5, 8), (5, 5, 5)))
    with pytest.raises(SystemExit, match="equal"):
        main(["simreal", str(log)])
    assert "MMRV = 0.000" in capsys.readouterr().out
