"""The planar walker of assets/walker2d.xml with Gymnasium's Walker2d reward.

Reward per control: forward speed + 1 while healthy - 0.001 |a|^2 (so the cost is its negative).
Healthy: torso height in (0.8, 2.0) and torso angle in (-1, 1). A control is 4 physics steps.

State (19): [time, qpos (9: x, z, torso angle, 6 joints), qvel (9)].
"""

from pathlib import Path

import numpy as np

from src.envs.mujoco_env import MuJoCoEnv

XML = str(Path(__file__).resolve().parents[2] / "assets" / "walker2d.xml")
HEALTHY_Z, HEALTHY_ANGLE = (0.8, 2.0), (-1.0, 1.0)
RESET_NOISE = 5e-3
CTRL_COST, FALL_COST, FALLEN_COST_PER_CONTROL = 1e-3, 20.0, 5.0


class Walker2d(MuJoCoEnv):
    episode_len = 500

    def __init__(self, nthread: int | None = None):
        super().__init__(XML, frame_skip=4, nthread=nthread)
        self._qpos0 = self.data.qpos.copy()
        self._nq = self.model.nq

    def _random_start(self, rng: np.random.Generator) -> None:
        self.data.qpos[:] = self._qpos0 + rng.uniform(-RESET_NOISE, RESET_NOISE, self.model.nq)
        self.data.qvel[:] = rng.uniform(-RESET_NOISE, RESET_NOISE, self.model.nv)

    @staticmethod
    def healthy(states: np.ndarray) -> np.ndarray:
        z, angle = states[..., 2], states[..., 3]
        return (
            (z > HEALTHY_Z[0])
            & (z < HEALTHY_Z[1])
            & (angle > HEALTHY_ANGLE[0])
            & (angle < HEALTHY_ANGLE[1])
        )

    def running_cost(self, states: np.ndarray, actions: np.ndarray) -> np.ndarray:
        forward_speed = states[..., 1 + self._nq]
        return -forward_speed - self.healthy(states) + CTRL_COST * np.sum(actions**2, axis=-1)

    def terminal_cost(self, states: np.ndarray) -> np.ndarray:
        return FALL_COST * ~self.healthy(states)

    def rollout_cost(self, states: np.ndarray, actions: np.ndarray) -> np.ndarray:
        """Score a rollout up to its first fall, then charge for the fall and each control after.

        Without this a plan could look cheap by falling early: the simulator keeps going after
        a fall, and sliding on the ground still counts as forward speed.
        """
        ok = self.healthy(states)
        live = np.ones_like(ok)
        live[:, 1:] = np.logical_and.accumulate(ok[:, :-1], axis=1)  # no fall before this control
        cost = np.where(live, self.running_cost(states, actions), 0.0).sum(axis=1)
        cost = cost + FALLEN_COST_PER_CONTROL * (~live).sum(axis=1) + FALL_COST * (~ok).any(axis=1)
        return np.where(np.isfinite(cost), cost, np.inf)

    def observation(self, states: np.ndarray) -> np.ndarray:
        """Gymnasium's 17 numbers: qpos without x, and qvel clipped to [-10, 10]."""
        qpos, qvel = states[..., 2 : 1 + self._nq], states[..., 1 + self._nq :]
        return np.concatenate([qpos, np.clip(qvel, -10.0, 10.0)], axis=-1)

    def summary(self, state: np.ndarray) -> str:
        return f"x {state[1]:6.2f}  height {state[2]:.2f}  forward speed {state[1 + self._nq]:5.2f}"
