"""A MuJoCo environment with threaded batch rollouts (mujoco.rollout)."""

import os

import mujoco
import numpy as np
from mujoco import rollout

from src.envs.base import BaseEnv

FULL = mujoco.mjtState.mjSTATE_FULLPHYSICS  # the state vector: [time, qpos, qvel]


class MuJoCoEnv(BaseEnv):
    def __init__(self, model_path: str, frame_skip: int = 1, nthread: int | None = None):
        self.model = mujoco.MjModel.from_xml_path(model_path)
        self.data = mujoco.MjData(self.model)
        self.frame_skip = frame_skip  # physics steps per control
        self.dt = self.model.opt.timestep * frame_skip  # seconds per control
        self.nstate = mujoco.mj_stateSize(self.model, FULL)
        self._rng = np.random.default_rng()
        nthread = nthread or os.cpu_count() or 1
        self._data_pool = [mujoco.MjData(self.model) for _ in range(nthread)]
        self._rollout = rollout.Rollout(nthread=nthread)

    def reset(self, state: np.ndarray | None = None, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        mujoco.mj_resetData(self.model, self.data)
        if state is not None:
            self.set_state(state)
        else:
            self._random_start(self._rng)
        mujoco.mj_forward(self.model, self.data)
        return self.observation(self.get_state())

    def _random_start(self, rng: np.random.Generator) -> None:
        """Write a random start into self.data.qpos / qvel. Default: the model's own start."""

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, dict]:
        self.data.ctrl[:] = action
        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)
        state = self.get_state()
        cost = float(self.running_cost(state, np.asarray(action, dtype=float)))
        return self.observation(state), cost, False, {}

    def get_state(self) -> np.ndarray:
        state = np.empty(self.nstate)
        mujoco.mj_getState(self.model, self.data, state, FULL)
        return state

    def set_state(self, state: np.ndarray) -> None:
        mujoco.mj_setState(self.model, self.data, np.asarray(state, dtype=float), FULL)

    def batch_rollout(
        self, initial_state: np.ndarray, action_sequences: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        K = action_sequences.shape[0]
        x0 = np.asarray(initial_state, dtype=float)
        if x0.ndim == 1:
            x0 = np.tile(x0, (K, 1))
        # each action is held for frame_skip physics steps
        ctrl = np.repeat(action_sequences, self.frame_skip, axis=1)
        states_full, _ = self._rollout.rollout(self.model, self._data_pool, x0, ctrl)
        # keep the state at the end of each control
        states = states_full[:, self.frame_skip - 1 :: self.frame_skip, :]
        return states, self.rollout_cost(states, action_sequences)

    def rollout_cost(self, states: np.ndarray, actions: np.ndarray) -> np.ndarray:
        """Total cost of each rollout. states (K, H, nstate), actions (K, H, nu) -> (K,)."""
        return self.running_cost(states, actions).sum(axis=1) + self.terminal_cost(states[:, -1])

    def step_batch(self, states: np.ndarray, actions: np.ndarray) -> np.ndarray:
        """One control from each of B states. states (B, nstate), actions (B, nu) -> (B, nstate)."""
        low, high = self.action_bounds
        next_states, _ = self.batch_rollout(states, np.clip(actions, low, high)[:, None, :])
        return next_states[:, 0]

    def observation(self, states: np.ndarray) -> np.ndarray:
        return states

    def terminal_cost(self, states: np.ndarray) -> np.ndarray:
        return np.zeros(states.shape[:-1])

    @property
    def action_dim(self) -> int:
        return self.model.nu

    @property
    def action_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        r = self.model.actuator_ctrlrange
        return r[:, 0].copy(), r[:, 1].copy()

    def summary(self, state: np.ndarray) -> str:
        """One line about a state, for progress printing."""
        return ""
