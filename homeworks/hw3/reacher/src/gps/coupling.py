"""Distances used by the whole-trajectory optimizer."""

import numpy as np

from src.envs.base import BaseEnv
from src.gps.rot import rot_rewards, state_features
from src.policy.deterministic_policy import DeterministicPolicy
from src.trajopt.path_integral import PriorCost


def state_tie(
    env: BaseEnv, policy_path: np.ndarray, eta: float, magnitude_scale: float | None = None
) -> PriorCost:
    """Score each candidate against the incoming policy's complete path from this reset."""
    student = state_features(
        env.tie_features(policy_path[1:]), magnitude_scale
    )  # omit the fixed reset on both sides

    def prior_cost(states: np.ndarray, _actions: np.ndarray) -> np.ndarray:
        return -eta * rot_rewards(
            student, state_features(env.tie_features(states), magnitude_scale)
        ).sum(axis=-1)

    return prior_cost


def action_tie(env: BaseEnv, policy: DeterministicPolicy, x0: np.ndarray, eta: float) -> PriorCost:
    """Optional action-copying baseline. Kept separate from the ROT method."""

    def prior_cost(states: np.ndarray, actions: np.ndarray) -> np.ndarray:
        K = states.shape[0]
        before = np.concatenate([np.tile(x0, (K, 1, 1)), states[:, :-1]], axis=1)
        return eta * np.sum((actions - policy.act(env.observation(before))) ** 2, axis=(1, 2))

    return prior_cost
