"""Gymnasium's Reacher-v5: a two-link arm that must bring its fingertip to a target.

assets/reacher.xml is a byte-for-byte copy of Gymnasium 1.2.3's model (MIT licence). A control
is 2 physics steps (0.02 s) and an episode is 50 controls. Reset, dynamics and reward are the
ones in Gymnasium's reacher_v5.py; tests/test_reacher_matches_gymnasium.py checks them against
Gymnasium itself.

State (9): [time, q0, q1, target x, target y, q0', q1', 0, 0].
Reward: -|fingertip - target| - |a|^2, so the cost here is |fingertip - target| + |a|^2.

One measured difference: Gymnasium reads the fingertip from a buffer that is one integrator
stage stale after a step. Here the fingertip is the arm's kinematics at the state itself, so
cost and observation are functions of the state (largest gap seen: 6.4e-4).
"""

from pathlib import Path

import numpy as np

from src.envs.mujoco_env import MuJoCoEnv

XML = str(Path(__file__).resolve().parents[2] / "assets" / "reacher.xml")
LINK0, LINK1 = 0.1, 0.11  # lengths (m): first link, and second link up to the fingertip


class Reacher(MuJoCoEnv):
    episode_len = 50

    def __init__(self, nthread: int | None = None):
        super().__init__(XML, frame_skip=2, nthread=nthread)
        self._qpos0 = self.data.qpos.copy()

    def _random_start(self, rng: np.random.Generator) -> None:
        # the same draws, in the same order, as Gymnasium's reset_model
        qpos = rng.uniform(-0.1, 0.1, self.model.nq) + self._qpos0
        while True:
            goal = rng.uniform(-0.2, 0.2, 2)
            if np.linalg.norm(goal) < 0.2:
                break
        qpos[-2:] = goal
        qvel = rng.uniform(-0.005, 0.005, self.model.nv)
        qvel[-2:] = 0.0
        self.data.qpos[:], self.data.qvel[:] = qpos, qvel

    @staticmethod
    def fingertip(states: np.ndarray) -> np.ndarray:
        a0 = states[..., 1]
        a1 = a0 + states[..., 2]
        return np.stack(
            [LINK0 * np.cos(a0) + LINK1 * np.cos(a1), LINK0 * np.sin(a0) + LINK1 * np.sin(a1)], -1
        )

    def tip_distance(self, states: np.ndarray) -> np.ndarray:
        return np.linalg.norm(self.fingertip(states) - states[..., 3:5], axis=-1)

    def running_cost(self, states: np.ndarray, actions: np.ndarray) -> np.ndarray:
        return self.tip_distance(states) + np.sum(actions**2, axis=-1)

    def observation(self, states: np.ndarray) -> np.ndarray:
        """Gymnasium's 10 numbers: cos q, sin q, target, arm velocities, fingertip - target."""
        q, target, qvel = states[..., 1:3], states[..., 3:5], states[..., 5:7]
        return np.concatenate(
            [np.cos(q), np.sin(q), target, qvel, self.fingertip(states) - target], axis=-1
        )

    def tie_features(self, states: np.ndarray) -> np.ndarray:
        """The two arm angles (rad), and the two arm velocities times one control period (rad)."""
        return np.concatenate([states[..., 1:3], self.dt * states[..., 5:7]], axis=-1)

    def summary(self, state: np.ndarray) -> str:
        return f"fingertip to target {self.tip_distance(state):.3f}"
