"""What an environment must provide for MPPI and for the GPS loop."""

from abc import ABC, abstractmethod

import numpy as np


class BaseEnv(ABC):
    @abstractmethod
    def reset(self, state: np.ndarray | None = None, seed: int | None = None) -> np.ndarray:
        """Reset to `state` if given, else to a random start (reproducible with `seed`)."""

    @abstractmethod
    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, dict]:
        """Advance one control. Returns (obs, cost, done, info)."""

    @abstractmethod
    def get_state(self) -> np.ndarray:
        """Full simulator state, enough to restore exactly."""

    @abstractmethod
    def set_state(self, state: np.ndarray) -> None:
        """Restore a state captured by get_state()."""

    @abstractmethod
    def running_cost(self, states: np.ndarray, actions: np.ndarray) -> np.ndarray:
        """Cost of each control. states (..., nstate) are the states the actions (..., nu) led to."""

    @abstractmethod
    def terminal_cost(self, states: np.ndarray) -> np.ndarray:
        """Cost of the last state. states (..., nstate) -> (...)."""

    @abstractmethod
    def observation(self, states: np.ndarray) -> np.ndarray:
        """What the policy sees, as a function of the state. (..., nstate) -> (..., nobs)."""

    @abstractmethod
    def batch_rollout(
        self, initial_state: np.ndarray, action_sequences: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Roll out K action sequences (K, H, nu) from initial_state: (nstate,) or (K, nstate).

        Returns states (K, H, nstate), the state after each control, and costs (K,).
        """

    @property
    @abstractmethod
    def action_dim(self) -> int: ...

    @property
    @abstractmethod
    def action_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """(low, high), each of shape (action_dim,)."""

    def tie_features(self, states: np.ndarray) -> np.ndarray:
        """The part of the state the state tie compares, scaled to one unit. (..., nstate) -> (..., d)."""
        raise NotImplementedError(f"{type(self).__name__} defines no state distance yet.")
