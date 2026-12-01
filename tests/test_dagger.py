import numpy as np
import pytest

from tools.dagger import aggregate, beta

todo = pytest.mark.xfail(strict=True, raises=NotImplementedError, reason="TODO(daniel)")

RNG = np.random.default_rng(0)
DATASET = {"state": RNG.random((4, 5), dtype=np.float32), "action": RNG.random((4, 7), dtype=np.float32)}
ROLLOUT = {
    "state": RNG.random((6, 5), dtype=np.float32),
    "policy_action": RNG.random((6, 7), dtype=np.float32),
    "expert_action": RNG.random((6, 7), dtype=np.float32),
    "intervening": np.array([False, True, True, False, False, True]),
}


@todo
def test_beta_starts_at_beta0():
    assert beta(0) == 1.0
    assert beta(0, beta0=0.8) == 0.8


@todo
def test_beta_never_increases_and_stays_a_probability():
    for beta0, decay in [(1.0, 0.5), (0.8, 0.9), (0.5, 0.0)]:
        bs = [beta(r, beta0, decay) for r in range(6)]
        assert all(a >= b for a, b in zip(bs, bs[1:]))
        assert all(0.0 <= b <= 1.0 for b in bs)


@todo
def test_beta_rejects_a_negative_round():
    with pytest.raises(ValueError):
        beta(-1)


@todo
def test_aggregate_appends_only_corrected_rows_with_expert_labels():
    out = aggregate(DATASET, ROLLOUT)
    n, hit = len(DATASET["state"]), ROLLOUT["intervening"]
    assert np.array_equal(out["state"][:n], DATASET["state"])
    assert np.array_equal(out["action"][:n], DATASET["action"])
    assert len(out["state"]) == len(out["action"]) == n + hit.sum()
    assert np.array_equal(out["state"][n:], ROLLOUT["state"][hit])
    assert np.array_equal(out["action"][n:], ROLLOUT["expert_action"][hit])
    assert not np.array_equal(out["action"][n:], ROLLOUT["policy_action"][hit])


@todo
def test_aggregate_without_intervention_returns_the_dataset():
    rollout = {**ROLLOUT, "intervening": np.zeros(6, bool)}
    out = aggregate(DATASET, rollout)
    assert np.array_equal(out["state"], DATASET["state"]) and np.array_equal(out["action"], DATASET["action"])


@todo
def test_aggregate_does_not_mutate_its_inputs():
    inputs = {("dataset", k): v for k, v in DATASET.items()} | {("rollout", k): v for k, v in ROLLOUT.items()}
    before = {k: v.copy() for k, v in inputs.items()}
    aggregate(DATASET, ROLLOUT)
    for k, v in inputs.items():
        assert np.array_equal(v, before[k]), k
