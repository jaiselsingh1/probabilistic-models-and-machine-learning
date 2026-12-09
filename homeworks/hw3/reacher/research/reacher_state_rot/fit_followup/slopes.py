"""Resolve the seed-31 directional derivative into individual resets, controls and layers."""

from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from src.gps.episode_step import (
    DYNAMIC,
    actor_linearization,
    episode_gradient,
    native_jacobians,
    transport_derivative,
)
from src.gps.policy_step import policy_rollout
from src.gps.rot import rot_rewards, state_features

from ..common import RAW, MeteredReacher, T, write_json
from ..confirm import RECEIPT, STEPS, read_actor, sha
from ..eta_check import OUT as TEACHERS
from ..eta_check import saved_first
from ..fit_check import OUT as FIT
from ..fit_check import SMALL, restored_stall_parent
from ..rebuild import capture

OUT = RAW / "fit_followup"
PROTOCOL = Path(__file__).with_name("PROTOCOL.md")


def inputs(env):
    parent = saved_first(31)
    with np.load(TEACHERS / "seed31/round2.npz") as raw:
        scale = float(raw["scale"])
        teacher = raw["teacher_states"][0]
    ref = state_features(env.tie_features(teacher[:, 1:]), scale)
    return parent["states"], parent["actions"], ref, scale


def recover_directions(env, ref):
    file = OUT / "directions.npz"
    if file.exists():
        return capture(file)
    actor, optimizer, x, u, scale = restored_stall_parent(env)
    base = episode_gradient(env, actor, x, u, ref, scale)
    gradient = parameters_to_vector([p.grad for p in actor.parameters()]).detach().double()
    theta = parameters_to_vector(actor.parameters()).detach()
    steps, slopes = [], []
    for i in range(STEPS):
        optimizer.step()
        step = parameters_to_vector(actor.parameters()).detach() - theta
        if i in (0, STEPS - 1):
            steps.append(step.numpy())
            slopes.append(gradient.dot(step.double()).item())
        vector_to_parameters(theta.clone(), actor.parameters())
    with np.load(FIT / "rejected.npz") as old:
        np.testing.assert_allclose(slopes, old["adjoint_slope"], rtol=0, atol=1e-11)
        np.testing.assert_allclose(base, old["incoming"], rtol=0, atol=1e-12)
    np.savez_compressed(
        file, theta=theta.numpy(), steps=steps, slopes=slopes, controls=env.controls
    )
    return capture(file)


def action_tangent(actor, env, states, direction):
    """Actor parameter JVP at fixed observations, including the final tanh."""
    params = {k: p.detach() for k, p in actor.named_parameters()}
    pieces = direction.split([p.numel() for p in params.values()])
    tangents = {
        k: piece.reshape_as(p) for (k, p), piece in zip(params.items(), pieces, strict=True)
    }
    obs = torch.as_tensor(env.observation(states), dtype=direction.dtype)
    _, v = torch.func.jvp(
        lambda ps: torch.func.functional_call(actor, ps, (obs,)), (params,), (tangents,)
    )
    return v.detach().double().numpy()


def adjoints(closed, g):
    lam = np.zeros((len(g), 4))
    result = np.empty_like(g)
    for t in reversed(range(T)):
        result[:, t] = lam + g[:, t]
        lam = np.einsum("bij,bi->bj", closed[:, t], result[:, t])
    return result


def matvec(matrix, vector):
    return np.einsum("btij,btj->bti", matrix, vector)


def rollout64(env, actor, roots):
    """Same plant, observations and weights, evaluated with a float64 network."""
    states, actions = [roots], []
    with torch.no_grad():
        for _ in range(T):
            obs = torch.as_tensor(env.observation(states[-1]), dtype=torch.float64)
            u = actor(obs).numpy()
            states.append(env.step_batch(states[-1], u))
            actions.append(u)
    return np.stack(states, 1), np.stack(actions, 1)


def sample(env, actor, theta, step, fraction, roots, ref, scale):
    paths, commands, losses = [], [], []
    for sign in (1, -1):
        vector_to_parameters(theta + sign * fraction * step, actor.parameters())
        if theta.dtype == torch.float64:
            x, u = rollout64(env, actor, roots)
        else:
            x, u = policy_rollout(env, actor, roots, T)
        paths.append(x)
        commands.append(u)
        losses.append(-rot_rewards(state_features(env.tie_features(x[:, 1:]), scale), ref).sum(-1))
    vector_to_parameters(theta.clone(), actor.parameters())
    return np.stack(paths), np.stack(commands), np.stack(losses)


def decompose(env):
    OUT.mkdir(exist_ok=True)
    file = OUT / "slopes.npz"
    if file.exists():
        return
    start = perf_counter()
    x, u, ref, scale = inputs(env)
    dirs = recover_directions(env, ref)
    before = env.controls
    actor = read_actor(RECEIPT / "seed31/actor_shared1.npz")
    theta = torch.from_numpy(dirs["theta"])
    a, b = native_jacobians(env, x[:, :-1], u)
    _, k = actor_linearization(actor, x[:, :-1])
    lifted = state_features(env.tie_features(x[:, 1:]), scale)
    _, grad = transport_derivative(lifted, ref)
    g = grad[..., :4] * np.array([1, 1, env.dt, env.dt])
    lam = adjoints(a + b @ k, g)
    predicted, measured, plant_term, actor_term, transport_term = [], [], [], [], []
    paths, commands = [], []
    old = capture(FIT / "rejected.npz")
    for i, vec in enumerate(dirs["steps"]):
        step = torch.from_numpy(vec)
        du = action_tangent(actor, env, x[:, :-1], step)
        nominal = np.einsum("bti,btij,btj->b", lam, b, du)
        np.testing.assert_allclose(nominal.mean(), dirs["slopes"][i], rtol=2e-4, atol=1e-7)
        predicted.append(nominal)
        for f in SMALL:
            xp, up, costs = sample(env, actor, theta, step, f, x[:, 0], ref, scale)
            for sign, loss in zip((1, -1), costs, strict=True):
                idx = np.flatnonzero(old["fractions"] == sign * f).item()
                np.testing.assert_allclose(loss, old["costs"][i, idx], rtol=0, atol=1e-10)
            dx = (xp[0][..., DYNAMIC] - xp[1][..., DYNAMIC]) / (2 * f)
            da = (up[0] - up[1]) / (2 * f)
            secant = (costs[0] - costs[1]) / (2 * f)
            plant = dx[:, 1:] - matvec(a, dx[:, :-1]) - matvec(b, da)
            policy = matvec(b, da - matvec(k, dx[:, :-1]) - du)
            pt = np.einsum("bti,bti->bt", lam, plant)
            at = np.einsum("bti,bti->bt", lam, policy)
            tr = secant - np.einsum("bti,bti->b", g, dx[:, 1:])
            np.testing.assert_allclose(
                nominal + pt.sum(1) + at.sum(1) + tr, secant, rtol=1e-8, atol=2e-8
            )
            measured.append(secant)
            plant_term.append(pt)
            actor_term.append(at)
            transport_term.append(tr)
            paths.append(xp)
            commands.append(up)

    def shaped(v):
        arr = np.stack(v)
        return arr.reshape(2, len(SMALL), *arr.shape[1:])

    np.savez_compressed(
        file,
        fractions=SMALL,
        predicted=predicted,
        measured=shaped(measured),
        plant=shaped(plant_term),
        actor=shaped(actor_term),
        transport=shaped(transport_term),
        paths=shaped(paths),
        commands=shaped(commands),
        g=g,
        lam=lam,
        A=a,
        B=b,
        controls=env.controls - before,
    )
    write_json(
        OUT / "slope_receipt.json",
        dict(
            protocol=sha(PROTOCOL),
            reconstruct=int(dirs["controls"]),
            decompose=env.controls - before,
            wall_seconds=perf_counter() - start,
        ),
    )


if __name__ == "__main__":
    decompose(MeteredReacher())
