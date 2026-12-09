"""Policy updates on a frozen set of teacher trajectories.

ROT uses only the teacher states. After the student's complete episode, the OT
coupling assigns its transition rewards. TD3 uses the student's own actions to
learn from those rewards. Cloning is a separate supervised baseline.
"""

import copy

import numpy as np
import torch
import torch.nn as nn

from src.envs.base import BaseEnv
from src.gps.rot import rot_rewards, state_features
from src.policy.deterministic_policy import DeterministicPolicy
from src.utils.config import GPSConfig, PolicyConfig


def f32(x: np.ndarray) -> torch.Tensor:
    return torch.as_tensor(x, dtype=torch.float32)


def policy_rollout(
    env: BaseEnv,
    policy: DeterministicPolicy,
    starts: np.ndarray,
    T: int,
    noise: float = 0.0,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """The policy alone, closed loop, from each start. Returns states (B, T + 1, nstate) and
    actions (B, T, nu). noise > 0 adds Gaussian noise to the actions (to collect data)."""
    low, high = env.action_bounds
    x = np.array(starts, dtype=float)
    states, actions = [x], []
    for _ in range(T):
        u = policy.act(env.observation(x))
        if noise > 0:
            u = np.clip(u + noise * rng.standard_normal(u.shape), low, high)
        x = env.step_batch(x, u)
        states.append(x)
        actions.append(u)
    return np.stack(states, axis=1), np.stack(actions, axis=1)


def clone(
    policy: DeterministicPolicy,
    optimizer: torch.optim.Optimizer,
    obs: np.ndarray,
    actions: np.ndarray,
    cfg: GPSConfig,
    gen: torch.Generator,
) -> dict:
    """cfg.updates Adam steps on |pi(obs) - actions|^2. obs (N, nobs), actions (N, nu)."""
    obs_t, act_t = f32(obs), f32(actions)
    for i in range(cfg.updates):
        b = torch.randint(0, len(obs_t), (cfg.batch_size,), generator=gen)
        loss = ((policy(obs_t[b]) - act_t[b]) ** 2).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if i == 0:
            first = loss.item()
    return {"clone_loss_first": first, "clone_loss_last": loss.item()}


class Critic(nn.Module):
    """Twin action-value estimates on the student's observation and executed command."""

    def __init__(self, obs_dim: int, act_dim: int, hidden: tuple[int, ...]):
        super().__init__()

        def q() -> nn.Sequential:
            layers, in_dim = [], obs_dim + act_dim
            for h in hidden:
                layers += [nn.Linear(in_dim, h), nn.SiLU()]
                in_dim = h
            return nn.Sequential(*layers, nn.Linear(in_dim, 1))

        self.q1, self.q2 = q(), q()

    def forward(self, obs, action) -> tuple[torch.Tensor, torch.Tensor]:
        h = torch.cat([obs, action], dim=-1)
        return self.q1(h).squeeze(-1), self.q2(h).squeeze(-1)


class ROTPolicyStep:
    """Fit on state-only ROT rewards. Recompute matches on replay when the reference changes."""

    def __init__(
        self,
        env: BaseEnv,
        policy: DeterministicPolicy,
        cfg: GPSConfig,
        pcfg: PolicyConfig,
        magnitude_scale: float | None = None,
    ):
        self.env, self.policy, self.cfg = env, policy, cfg
        self.magnitude_scale = magnitude_scale
        self.critic = Critic(policy.obs_dim, policy.act_dim, pcfg.hidden_dims)
        self.policy_target = copy.deepcopy(policy)
        self.critic_target = copy.deepcopy(self.critic)
        self.opt_policy = torch.optim.Adam(policy.parameters(), pcfg.lr)
        self.opt_critic = torch.optim.Adam(self.critic.parameters(), pcfg.lr)
        self.start_index = np.zeros(0, dtype=int)  # which start each stored episode is from
        self.states = None  # (E, T + 1, nstate)
        self.actions = None  # (E, T, nu)

    def collect(self, starts: np.ndarray, rng: np.random.Generator) -> None:
        """Add cfg.episodes_per_start noisy episodes of the policy from each start."""
        c = self.cfg
        index = np.repeat(np.arange(len(starts)), c.episodes_per_start)
        X, U = policy_rollout(
            self.env, self.policy, starts[index], c.episode_len, c.explore_noise, rng
        )
        first = self.states is None
        self.start_index = np.concatenate([self.start_index, index])
        self.states = X if first else np.concatenate([self.states, X])
        self.actions = U if first else np.concatenate([self.actions, U])

    def _norm(self, obs: torch.Tensor) -> torch.Tensor:
        return (obs - self.policy.obs_mean) / self.policy.obs_std

    def update(self, reference: np.ndarray, gen: torch.Generator) -> dict:
        """Relabel complete student episodes against their own reset's current teacher."""
        c, env = self.cfg, self.env
        X, U = self.states, self.actions
        E, T = U.shape[:2]
        if not np.array_equal(X[:, 0], reference[self.start_index, 0]):
            raise ValueError("ROT requires teacher and student episodes from the same reset")
        student = env.tie_features(X[:, 1:])
        teacher = env.tie_features(reference[:, 1:])[self.start_index]
        rewards = rot_rewards(
            state_features(student, self.magnitude_scale),
            state_features(teacher, self.magnitude_scale),
        )

        def flat(a):
            return f32(a.reshape(E * T, -1))

        obs, obs_next = flat(env.observation(X[:, :-1])), flat(env.observation(X[:, 1:]))
        act, reward = flat(U), flat(rewards)[:, 0]
        last = torch.arange(E * T) % T == T - 1

        for i in range(c.updates):
            b = torch.randint(0, len(obs), (c.batch_size,), generator=gen)
            with torch.no_grad():
                smoothing = torch.randn((c.batch_size, act.shape[1]), generator=gen)
                smoothing = (smoothing * c.target_noise).clamp(-c.target_clip, c.target_clip)
                a_next = (self.policy_target(obs_next[b]) + smoothing).clamp(-1, 1)
                q_next = torch.minimum(*self.critic_target(self._norm(obs_next[b]), a_next))
                y = reward[b] + (~last[b]) * q_next  # undiscounted finite episode
            q1, q2 = self.critic(self._norm(obs[b]), act[b])
            critic_loss = ((q1 - y) ** 2).mean() + ((q2 - y) ** 2).mean()
            self.opt_critic.zero_grad(set_to_none=True)
            critic_loss.backward()
            self.opt_critic.step()

            if i % c.policy_delay == 0:
                # the policy's gradient: d critic / d action at the policy's own action
                q_pi, _ = self.critic(self._norm(obs[b]), self.policy(obs[b]))
                policy_loss = -q_pi.mean()
                self.opt_policy.zero_grad(set_to_none=True)
                policy_loss.backward()
                self.opt_policy.step()
                with torch.no_grad():
                    pairs = ((self.policy, self.policy_target), (self.critic, self.critic_target))
                    for net, target in pairs:
                        for p, p_target in zip(net.parameters(), target.parameters()):
                            p_target.mul_(1 - c.tau).add_(c.tau * p)
        return {
            "critic_loss_last": critic_loss.item(),
            "rot_replay_cost": float(-rewards.sum(axis=1).mean()),
            "episodes": int(E),
        }
