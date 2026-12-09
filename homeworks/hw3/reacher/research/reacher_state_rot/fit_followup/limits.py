"""Locate the native joint-limit branch crossing and verify the limiting derivative."""

import mujoco
import numpy as np
import torch
from torch.nn.utils import vector_to_parameters

from src.envs.mujoco_env import FULL
from src.envs.reacher import LINK0, LINK1
from src.gps.episode_step import (
    DYNAMIC,
    actor_linearization,
    native_jacobians,
    transport_derivative,
)
from src.gps.rot import ENTROPY, _directions, state_features

from ..common import MeteredReacher, T, write_json
from ..confirm import RECEIPT, read_actor
from ..rebuild import capture
from .slopes import OUT, action_tangent, adjoints, inputs, rollout64, sample

WIDTHS = (1e-5, 1e-6, 1e-7, 1e-8)
FRACTIONS = 4.0 ** (-np.arange(3, 15))


def tight_loss(x, y):
    """Independent balanced Sinkhorn computation of the same entropic plan and score."""
    cost = np.clip(1 - _directions(x) @ _directions(y).swapaxes(-1, -2), 0, 2)
    kernel = np.exp(-cost / ENTROPY)
    v = np.ones(cost.shape[:-2] + (cost.shape[-1],))
    for k in range(10_000):
        u = (1 / T) / np.einsum("bij,bj->bi", kernel, v)
        v = (1 / T) / np.einsum("bij,bi->bj", kernel, u)
        if k % 8 == 0 and abs(T * u * np.einsum("bij,bj->bi", kernel, v) - 1).max() < 1e-11:
            return np.einsum("bi,bij,bj,bij->b", u, kernel, v, cost)
    raise ValueError("tight Sinkhorn did not reach its marginal tolerance")


def feedback64(actor, states):
    z = torch.tensor(states[..., DYNAMIC], dtype=torch.float64, requires_grad=True)
    q, v = z[..., :2], z[..., 2:]
    q01 = q.sum(-1)
    tip = torch.stack(
        [LINK0 * q[..., 0].cos() + LINK1 * q01.cos(), LINK0 * q[..., 0].sin() + LINK1 * q01.sin()],
        axis=-1,
    )
    target = torch.as_tensor(states[..., 3:5], dtype=torch.float64)
    a = actor(torch.cat([q.cos(), q.sin(), target, v, tip - target], dim=-1))
    return np.stack(
        [
            torch.autograd.grad(a[..., i].sum(), z, retain_graph=True)[0].detach().numpy()
            for i in range(2)
        ],
        axis=-2,
    )


def rk_stages(env, state, u):
    """Read active elbow-limit rows at every internal RK evaluation of one real control."""
    data = mujoco.MjData(env.model)
    mujoco.mj_setState(env.model, data, state, FULL)
    data.ctrl[:] = u
    joint = env.model.joint("joint1").id
    kind = int(mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT)
    angles, active = [], []

    def record(model, d):
        angles.append(float(d.qpos[1]))
        active.append(int(np.any((d.efc_type[: d.nefc] == kind) & (d.efc_id[: d.nefc] == joint))))

    prev = mujoco.get_mjcb_control()
    if prev is not None:
        raise RuntimeError("an existing MuJoCo callback is active")
    try:
        mujoco.set_mjcb_control(record)
        for _ in range(env.frame_skip):
            mujoco.mj_step(env.model, data)
    finally:
        mujoco.set_mjcb_control(prev)
    return dict(
        angles=angles, active=active, end_angle=float(data.qpos[1]), end_speed=float(data.qvel[1])
    )


def run():
    outfile = OUT / "limit_precision.npz"
    if outfile.exists():
        return
    env = MeteredReacher()
    x, u, ref, scale = inputs(env)
    dirs = capture(OUT / "directions.npz")
    archive = capture(OUT / "slopes.npz")
    src = RECEIPT / "seed31/actor_shared1.npz"
    root, t = np.unravel_index(abs(archive["plant"][0, 1]).argmax(), archive["plant"][0, 1].shape)
    stages = []
    for shift in (0.0, 1e-5, -1e-5, 1e-6, -1e-6, 1e-7, -1e-7):
        state = x[root, t].copy()
        state[2] += shift
        rows = rk_stages(env, state, u[root, t])
        if shift == 0:
            np.testing.assert_allclose(
                [rows["end_angle"], rows["end_speed"]], x[root, t + 1, [2, 6]], atol=1e-12
            )
        stages.append(dict(shift=shift, **rows))
    write_json(OUT / "rk_stages.json", dict(root=int(root), control=int(t + 1), stages=stages))

    predictions, one_transition, local_entry = [], [], []
    promoted, stable = [], []
    for double in (False, True):
        actor = read_actor(src)
        theta = torch.from_numpy(dirs["theta"]).clone()
        if double:
            actor.double()
            theta = theta.double()
            xd, ud = rollout64(env, actor, x[:, 0])
            k = feedback64(actor, xd[:, :-1])
        else:
            xd, ud = x, u
            _, k = actor_linearization(actor, xd[:, :-1])
        steps = [torch.from_numpy(s).to(theta.dtype) for s in dirs["steps"]]
        du = [action_tangent(actor, env, xd[:, :-1], s) for s in steps]
        lifted = state_features(env.tie_features(xd[:, 1:]), scale)
        _, grad = transport_derivative(lifted, ref)
        g = grad[..., :4] * np.array([1, 1, env.dt, env.dt])
        base_a, base_b = None, None

        def predict(a, b):
            lam = adjoints(a + b @ k, g)
            return np.stack([np.einsum("bti,btij,btj->b", lam, b, v) for v in du])

        for h in WIDTHS:
            if not double and h == WIDTHS[0]:
                a, b = archive["A"], archive["B"]
            else:
                a, b = native_jacobians(env, xd[:, :-1], ud, h=h)
            if h == WIDTHS[0]:
                base_a, base_b = a, b
            patch_a, patch_b = base_a.copy(), base_b.copy()
            patch_a[root, t], patch_b[root, t] = a[root, t], b[root, t]
            one_transition.append(predict(patch_a, patch_b))
            predictions.append(predict(a, b))
            local_entry.append(a[root, t, 3, 1])
        if double:
            for s in steps:
                for f in FRACTIONS:
                    paths, _, losses = sample(env, actor, theta, s, float(f), xd[:, 0], ref, scale)
                    good = [
                        tight_loss(state_features(env.tie_features(p[:, 1:]), scale), ref)
                        for p in paths
                    ]
                    promoted.append((losses[0] - losses[1]) / (2 * f))
                    stable.append((good[0] - good[1]) / (2 * f))
            precision_baseline = np.max(abs(xd[..., DYNAMIC] - x[..., DYNAMIC]), axis=(1, 2))
        vector_to_parameters(theta.clone(), actor.parameters())
    np.savez_compressed(
        outfile,
        root=root,
        control=t + 1,
        widths=WIDTHS,
        fractions=FRACTIONS,
        predicted=np.asarray(predictions).reshape(2, len(WIDTHS), 2, -1),
        replaced=np.asarray(one_transition).reshape(2, len(WIDTHS), 2, -1),
        local_entry=np.asarray(local_entry).reshape(2, len(WIDTHS)),
        fp64=np.asarray(promoted).reshape(2, len(FRACTIONS), -1),
        fp64_tight=np.asarray(stable).reshape(2, len(FRACTIONS), -1),
        nominal_state_change=precision_baseline,
        batched_controls=env.controls,
        instrumented_controls=len(stages),
    )


if __name__ == "__main__":
    run()
