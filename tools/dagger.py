"""DAgger pieces for teleop corrections: who acts in each round, and how a rollout is folded into the dataset.

Both are TODO(daniel). Shapes follow teleop/record.py: state (5,) = lift, arm, wrist_yaw, wrist_pitch,
gripper; action (7,) = those five targets + base_v, base_w.
"""

import numpy as np


def beta(round_idx: int, beta0: float = 1.0, decay: float = 0.5) -> float:
    """Probability that the expert (the teleoperator) acts in DAgger round `round_idx`.

    Inputs: round_idx >= 0 (round 0 is the first round after the behaviour-cloning baseline);
    beta0 in [0, 1] is the round-0 value; decay in [0, 1] shrinks it each round.
    Output: a float in [0, 1].
    Invariants: beta(0) == beta0; non-increasing in round_idx; always within [0, 1];
    a negative round_idx raises ValueError.
    """
    raise NotImplementedError("TODO(daniel)")


def aggregate(dataset: dict[str, np.ndarray], rollout: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Fold one rollout's human corrections into the training set.

    Inputs: dataset {"state": (N, 5), "action": (N, 7)};
    rollout {"state": (T, 5), "policy_action": (T, 7), "expert_action": (T, 7), "intervening": (T,) bool}.
    Output: {"state": (N + M, 5), "action": (N + M, 7)} with M = intervening.sum(): the dataset rows
    unchanged and in order, then the rollout rows where the human intervened, labelled with
    expert_action (never policy_action).
    Invariants: neither input is mutated; with no intervention the output equals the dataset.
    """
    raise NotImplementedError("TODO(daniel)")
