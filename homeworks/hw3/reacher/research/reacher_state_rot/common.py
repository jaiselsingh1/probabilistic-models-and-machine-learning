"""Native Reacher evidence and control accounting."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from scripts.gps_train import rollout
from src.envs.reacher import Reacher
from src.gps.rot import rot_rewards
from src.policy.deterministic_policy import DeterministicPolicy
from src.trajopt.path_integral import PathIntegralOptimizer
from src.utils.config import load

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"
T = 50


class MeteredReacher(Reacher):
    def __init__(self, nthread=None):
        super().__init__(nthread)
        self.controls = 0

    def batch_rollout(self, initial_state, action_sequences):
        self.controls += int(np.prod(action_sequences.shape[:2]))
        return super().batch_rollout(initial_state, action_sequences)


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def stats(env, states, actions):
    tip = env.tip_distance(states[..., 1:, :]).sum(-1)
    effort = np.square(actions).sum(axis=(-1, -2))
    return np.stack([-(tip + effort), tip, effort, (abs(actions) >= 0.99).mean(axis=(-1, -2))], -1)


def distance(env, states, reference, scale=None):
    x, y = env.tie_features(states[..., 1:, :]), env.tie_features(reference[..., 1:, :])
    if scale is not None:
        x = np.concatenate([x, np.full_like(x[..., :1], scale)], -1)
        y = np.concatenate([y, np.full_like(y[..., :1], scale)], -1)
    return -rot_rewards(x, y).sum(-1)


def teacher_bank(env, roots, seed, cfg=None):
    cfg = cfg or load("reacher").trajopt
    solver = PathIntegralOptimizer(env, seed=seed)
    before, t0 = env.controls, perf_counter()
    us, passes = [], []
    for x in roots:
        u, info = solver.optimize(x, T, cfg)
        if not info["converged"]:
            raise RuntimeError(f"teacher hit pass cap at {x}")
        us.append(u)
        passes.append(info["passes"])
    us = np.stack(us)
    xs = rollout(env, roots, us)
    return xs, us, np.array(passes), env.controls - before, perf_counter() - t0


def new_actor(seed):
    torch.manual_seed(seed)
    return DeterministicPolicy(10, 2, load("reacher").policy)


def scale_from_training(env, xs):
    return float(np.sqrt((env.tie_features(xs[:, 1:]) ** 2).sum(-1).mean()))


def enact(env, actor, starts, noise=None, gain=1.0):
    x = [starts]
    us = []
    for t in range(T):
        a = gain * actor.act(env.observation(x[-1]))
        if noise is not None:
            a = a + noise[:, t]
        u = np.clip(a, -1, 1)
        us.append(u)
        x.append(env.step_batch(x[-1], u))
    return np.stack(x, 1), np.stack(us, 1)
