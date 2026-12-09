"""Warm-start a state-only episode fit from each frozen action clone."""

import copy
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import tyro
from torch.nn.utils import parameters_to_vector

from src.gps.episode_step import (
    EpisodePolicyStep,
    episode_gradient,
    native_jacobians,
    transport_derivative,
)
from src.gps.policy_step import policy_rollout
from src.gps.rot import state_features

from ..common import RAW, MeteredReacher, T, distance, write_json
from ..confirm import SEEDS, read_actor, save_actor, sha
from ..eta_check import OUT as DEMOS
from ..fit_followup.limits import feedback64
from ..fit_followup.slopes import action_tangent, adjoints, rollout64, sample
from ..rebuild import capture, loads

OUT = RAW / "clone_start"
HERE = Path(__file__).resolve().parent
SPEC = HERE / "PROTOCOL.md"
EXTENSION = HERE / "LINE_SEARCH.md"
MILESTONES = (0, 16, 32, 48, 64)


def fit_folder(seed, extended):
    return (OUT / "extended" if extended else OUT) / f"seed{seed}"


def teacher(seed):
    folder = DEMOS / f"seed{seed}"
    path = folder / "round4.npz"
    assert sha(path) == loads(folder / "freeze.json")["files"][path.name]
    with np.load(path) as z:
        assert z["weights"][0] == 0
        return z["teacher_states"][0], float(z["scale"])


class CheckedJacobian:
    """Narrow the centered stencil until consecutive one-control Jacobians agree."""

    def __init__(self):
        self.refinements = []

    def __call__(self, env, states, actions):
        starts, horizon = states.shape[:2]
        x = states.reshape(-1, 1, states.shape[-1])
        u = actions.reshape(-1, 1, actions.shape[-1])
        unsettled = np.arange(len(x))
        a, b = native_jacobians(env, x, u, h=1e-6)
        counts = []
        for h in (1e-7, 1e-8, 1e-9):
            fine_a, fine_b = native_jacobians(env, x[unsettled], u[unsettled], h=h)
            coarse = np.concatenate((a[unsettled], b[unsettled]), axis=-1)
            fine = np.concatenate((fine_a, fine_b), axis=-1)
            assert np.isfinite(fine).all() and np.isfinite(coarse).all()
            tolerance = 1e-4 * (1 + np.maximum(abs(coarse), abs(fine)))
            differs = np.any(abs(coarse - fine) > tolerance, axis=(1, 2, 3))
            a[unsettled], b[unsettled] = fine_a, fine_b
            unsettled = unsettled[differs]
            counts.append(len(unsettled))
            if len(unsettled) == 0:
                self.refinements.append(counts + [0] * (3 - len(counts)))
                return a.reshape(starts, horizon, 4, 4), b.reshape(starts, horizon, 4, 2)
        raise ArithmeticError(
            f"Unresolved native derivative at {np.unravel_index(unsettled, (starts, horizon))}"
        )


def validate_direction(env, parent, teacher_paths, scale):
    """Measure the first Adam proposal in a higher-precision independent native rollout."""
    roots = teacher_paths[:, 0]
    ref = state_features(env.tie_features(teacher_paths[:, 1:]), scale)
    check = CheckedJacobian()
    fit = copy.deepcopy(parent)
    x, u = policy_rollout(env, fit, roots, T)
    episode_gradient(env, fit, x, u, ref, scale, jacobian=check)
    old = parameters_to_vector(fit.parameters()).detach()
    torch.optim.Adam(fit.parameters(), lr=3e-4).step()
    direction = (parameters_to_vector(fit.parameters()).detach() - old).double()
    model = copy.deepcopy(parent).double()
    x, u = rollout64(env, model, roots)
    a, b = check(env, x[:, :-1], u)
    feedback = feedback64(model, x[:, :-1])
    g = transport_derivative(state_features(env.tie_features(x[:, 1:]), scale), ref)[1][..., :4]
    g = g * np.array([1, 1, env.dt, env.dt])
    lam = adjoints(a + b @ feedback, g)
    du = action_tangent(model, env, x[:, :-1], direction)
    expected = np.einsum("bti,btij,btj->b", lam, b, du)
    theta = parameters_to_vector(model.parameters()).detach()
    fractions = np.array([2.0**-20, 2.0**-22])
    measured = []
    for f in fractions:
        _, _, v = sample(env, model, theta, direction, f, roots, ref, scale)
        measured.append((v[0] - v[1]) / (2 * f))
    return dict(
        expected=expected,
        measured=measured,
        fractions=fractions,
        direction=direction.numpy(),
        refinements=check.refinements,
    )


def fit(seed, env, extended):
    folder = fit_folder(seed, extended)
    spec = EXTENSION if extended else SPEC
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "freeze.json").exists():
        receipt = loads(folder / "freeze.json")
        assert receipt["spec"] == sha(spec)
        for name, digest in receipt["checkpoints"].items():
            assert sha(folder / name) == digest
        return
    before, t0 = env.controls, perf_counter()
    base = RAW / "fit_followup" / f"clone{seed}"
    parent_file = base / "supervised.npz"
    assert sha(parent_file) == loads(base / "supervised.json")["checkpoint"]
    paths, scale = teacher(seed)
    parent = read_actor(parent_file)
    if extended:
        assert loads(fit_folder(seed, False) / "freeze.json")["parent"] == sha(parent_file)
        diag = capture(fit_folder(seed, False) / "first_direction.npz")
    else:
        diag = validate_direction(env, parent, paths, scale)
        np.savez_compressed(folder / "first_direction.npz", **diag)
    np.testing.assert_allclose(diag["measured"][-1], diag["expected"], rtol=0.002, atol=5e-5)
    check_controls = env.controls - before
    check = CheckedJacobian()
    step = EpisodePolicyStep(env, parent, scale, jacobian=check)
    if extended:
        step.fractions = tuple(4.0 ** (-j) for j in range(9))
    xs, us, history = [], [], []
    x, u = policy_rollout(env, parent, paths[:, 0], T)
    for n in MILESTONES:
        if n:
            h, x, u = step.update(paths, 16)
            history.extend(h)
        save_actor(folder / f"actor{n}.npz", parent)
        xs.append(x)
        us.append(u)
    history = np.asarray(history)
    # The existing gradient scorer balances 64 paths together; the trial scorer
    # balances them in chunks. Both use the same marginal stopping tolerance.
    np.testing.assert_allclose(history[1:, 0], history[:-1, -2], atol=3e-6, rtol=0)
    assert np.all(history[:, -2] <= history[:, 0] + 1e-12)
    for n, trace in zip(MILESTONES[1:], xs[1:], strict=True):
        np.testing.assert_allclose(
            distance(env, trace, paths, scale).mean(), history[n - 1, -2], atol=3e-6, rtol=0
        )
    np.savez_compressed(
        folder / "training.npz",
        states=xs,
        actions=us,
        history=history,
        refinements=check.refinements,
        scale=scale,
    )
    np.testing.assert_array_equal(
        capture(folder / "actor0.npz")["net.0.weight"], capture(parent_file)["net.0.weight"]
    )
    checkpoints = {f"actor{n}.npz": sha(folder / f"actor{n}.npz") for n in MILESTONES}
    write_json(
        folder / "freeze.json",
        dict(
            seed=seed,
            spec=sha(spec),
            parent=sha(parent_file),
            checkpoints=checkpoints,
            training=sha(folder / "training.npz"),
            check_controls=check_controls,
            fit_controls=env.controls - before - check_controls,
            seconds=perf_counter() - t0,
        ),
    )
    print(
        f"seed {seed} frozen, {np.count_nonzero(history[:, -1])}/64 proposals accepted", flush=True
    )


def run(extended: bool = False):
    env = MeteredReacher()
    for seed in SEEDS:
        fit(seed, env, extended)


if __name__ == "__main__":
    tyro.cli(run)
