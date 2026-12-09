"""A direct state-only episode update for the native two-joint Reacher.

The Sinkhorn objective used for *scoring* is <G(C), C>. Its derivative includes
the change of the balanced transport plan. Native central differences cover both
physics substeps of each control. A closed-loop discrete adjoint then differentiates
the actor along its own path. The teacher supplies only states.
"""

import numpy as np
import torch
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from src.envs.reacher import LINK0, LINK1, Reacher
from src.gps.policy_step import f32, policy_rollout
from src.gps.rot import ENTROPY, _directions, rot_rewards, state_features, transport_plan
from src.policy.deterministic_policy import DeterministicPolicy

DYNAMIC = [1, 2, 5, 6]  # q0, q1, v0, v1 in native mjSTATE_FULLPHYSICS


def transport_derivative(student, teacher):
    """Episode costs and their derivatives w.r.t. unnormalized student features."""
    x, y = _directions(student), _directions(teacher)
    cost = np.clip(1 - x @ y.swapaxes(-1, -2), 0, 2)
    plan = transport_plan(cost)
    n, m = plan.shape[-2:]
    # Project C onto additive row and column potentials in the G-weighted norm.
    # Fix the last column potential to zero to remove the additive gauge freedom.
    weighted = plan * cost
    system = np.zeros((len(x), n + m - 1, n + m - 1))
    i, j = np.arange(n), n + np.arange(m - 1)
    system[:, i, i] = plan.sum(-1)
    system[:, j, j] = plan.sum(-2)[:, :-1]
    system[:, :n, n:] = plan[:, :, :-1]
    system[:, n:, :n] = plan[:, :, :-1].transpose(0, 2, 1)
    rhs = np.concatenate([weighted.sum(-1), weighted.sum(-2)[:, :-1]], axis=-1)
    dual = np.linalg.solve(system, rhs[..., None])[..., 0]
    v = np.pad(dual[:, n:], ((0, 0), (0, 1)))
    derivative = plan * (1 - (cost - dual[:, :n, None] - v[:, None]) / ENTROPY)
    dz = -(derivative @ y)
    dx = dz - x * (x * dz).sum(-1, keepdims=True)
    norm = np.linalg.norm(student, axis=-1, keepdims=True)
    if np.any(norm == 0):
        raise ValueError("cosine is not differentiable at the zero vector; use a positive lift")
    return weighted.sum((-1, -2)), dx[..., :-1] / norm


def native_jacobians(env, states, actions, h=1e-5):
    """Jacobian of a *whole control* in the four dynamic coordinates and two commands."""
    b, t, _ = actions.shape
    x = np.broadcast_to(states[:, :, None, :], (b, t, 12, states.shape[-1])).copy()
    u = np.broadcast_to(actions[:, :, None, :], (b, t, 12, 2)).copy()
    for j, k in enumerate(DYNAMIC):
        x[:, :, 2 * j, k] += h
        x[:, :, 2 * j + 1, k] -= h
    for j in range(2):
        u[:, :, 8 + 2 * j, j] += h
        u[:, :, 9 + 2 * j, j] -= h
    nxt = env.step_batch(x.reshape(-1, x.shape[-1]), u.reshape(-1, 2))[:, DYNAMIC].reshape(
        b, t, 12, 4
    )
    jac = ((nxt[:, :, ::2] - nxt[:, :, 1::2]) / (2 * h)).swapaxes(-1, -2)
    return jac[..., :4], jac[..., 4:]


def actor_linearization(policy, states):
    """Actor outputs with parameter graph, and d(action)/d(q,v) for feedback."""
    z = torch.tensor(states[..., DYNAMIC], dtype=torch.float64, requires_grad=True)
    q, v = z[..., :2], z[..., 2:]
    q01 = q[..., 0] + q[..., 1]
    tip = torch.stack(
        [LINK0 * q[..., 0].cos() + LINK1 * q01.cos(), LINK0 * q[..., 0].sin() + LINK1 * q01.sin()],
        -1,
    )
    target = torch.tensor(states[..., 3:5], dtype=torch.float64)
    obs = torch.cat([q.cos(), q.sin(), target, v, tip - target], -1).float()
    a = policy(obs)
    jac = np.stack(
        [
            torch.autograd.grad(a[..., i].sum(), z, retain_graph=True)[0].detach().numpy()
            for i in range(2)
        ],
        axis=-2,
    )
    return a, jac


def episode_gradient(
    env, policy, states, actions, reference_features, scale, *, jacobian=native_jacobians
):
    """Populate parameter gradients for the mean standalone episode transport cost."""
    x = state_features(env.tie_features(states[:, 1:]), scale)
    loss, feature_grad = transport_derivative(x, reference_features)
    g = feature_grad[..., :4] * np.array([1, 1, env.dt, env.dt])
    A, B = jacobian(env, states[:, :-1], actions)
    a, feedback = actor_linearization(policy, states[:, :-1])
    closed = A + B @ feedback
    lam = np.zeros((len(states), 4))
    action_grad = np.empty_like(actions)
    for t in reversed(range(actions.shape[1])):
        lam += g[:, t]
        action_grad[:, t] = np.einsum("bxi,bx->bi", B[:, t], lam)
        lam = np.einsum("bxy,bx->by", closed[:, t], lam)
    policy.zero_grad(set_to_none=True)
    a.backward(f32(action_grad / len(states)))
    return loss


class EpisodePolicyStep:
    """Full-batch Adam direction, checked against native state-only loss at each trial."""

    fractions = (1.0, 0.25, 0.0625)

    def __init__(
        self,
        env: Reacher,
        policy: DeterministicPolicy,
        scale: float,
        lr=3e-4,
        *,
        jacobian=native_jacobians,
    ):
        if not isinstance(env, Reacher):
            raise TypeError("this native derivative is implemented for Reacher")
        self.env, self.policy, self.scale = env, policy, scale
        self.jacobian = jacobian
        self.optimizer = torch.optim.Adam(policy.parameters(), lr=lr)

    def update(self, reference, steps):
        env, policy = self.env, self.policy
        roots = reference[:, 0]
        ref = state_features(env.tie_features(reference[:, 1:]), self.scale)
        horizon = reference.shape[1] - 1
        x, u = policy_rollout(env, policy, roots, horizon)
        history = []
        for _ in range(steps):
            loss = episode_gradient(env, policy, x, u, ref, self.scale, jacobian=self.jacobian)
            old = parameters_to_vector(policy.parameters()).detach().clone()
            self.optimizer.step()
            delta = parameters_to_vector(policy.parameters()).detach() - old
            best = float(loss.mean())
            picked = 0.0
            trials = []
            for f in self.fractions:
                vector_to_parameters(old + f * delta, policy.parameters())
                xc, uc = policy_rollout(env, policy, roots, horizon)
                d = (
                    -rot_rewards(state_features(env.tie_features(xc[:, 1:]), self.scale), ref)
                    .sum(-1)
                    .mean()
                )
                trials.append(float(d))
                if d < best:
                    best, picked, x, u = float(d), f, xc, uc
            vector_to_parameters(old + picked * delta, policy.parameters())
            history.append([float(loss.mean()), *trials, best, picked])
        return np.array(history), x, u
