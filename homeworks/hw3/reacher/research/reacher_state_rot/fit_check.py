"""Test action copying and diagnose a stalled Reacher fit on frozen demonstrations."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from scripts.gps_train import rollout, start_states
from src.gps.episode_step import EpisodePolicyStep, episode_gradient
from src.gps.policy_step import f32, policy_rollout
from src.gps.rot import rot_rewards, state_features

from .common import RAW, MeteredReacher, T, write_json
from .confirm import RECEIPT, SEEDS, STEPS, N, read_actor, save_actor, sha
from .eta_check import OUT as TEACHERS
from .eta_check import saved_first
from .eta_trial import EVAL_FIRST
from .rebuild import capture, native

OUT = RAW / "fit_check"
PROTOCOL = Path(__file__).with_name("FIT_CHECK.md")
FRESH = 89500
SMALL = np.array([1 / 64, 1 / 256, 1 / 1024, 1 / 4096, 1 / 16384])
FRACTIONS = np.r_[EpisodePolicyStep.fractions, SMALL, -SMALL]


def clone_round(actor, optimizer, obs, labels):
    """Match the full-batch ROT update schedule using pre-control action regression."""
    x, y = f32(obs), f32(labels)

    def loss():
        return (actor(x) - y).square().mean()

    history = []
    for _ in range(STEPS):
        optimizer.zero_grad(set_to_none=True)
        incoming = loss()
        incoming.backward()
        old = parameters_to_vector(actor.parameters()).detach()
        optimizer.step()
        direction = parameters_to_vector(actor.parameters()).detach() - old
        best, picked = incoming.item(), 0.0
        trials = []
        with torch.no_grad():
            for fraction in EpisodePolicyStep.fractions:
                vector_to_parameters(old + fraction * direction, actor.parameters())
                trial = loss().item()
                trials.append(trial)
                if trial < best:
                    best, picked = trial, fraction
            vector_to_parameters(old + picked * direction, actor.parameters())
        history.append([incoming.item(), *trials, best, picked])
    return np.asarray(history)


def fit_clones(env):
    freeze = {}
    for seed in SEEDS:
        archive = RECEIPT / f"seed{seed}"
        source = TEACHERS / f"seed{seed}"
        bank_hashes = json.loads((source / "freeze.json").read_text())["files"]
        parent = saved_first(seed)
        actor = read_actor(archive / "actor_initial.npz")
        optimizer = torch.optim.Adam(actor.parameters(), lr=3e-4)
        folder = OUT / f"seed{seed}"
        folder.mkdir()
        histories = []
        for r in range(1, 5):
            if r == 1:
                states, labels = parent["teacher"], parent["teacher_actions"]
            else:
                path = source / f"round{r}.npz"
                assert sha(path) == bank_hashes[path.name]
                with np.load(path) as z:
                    assert z["weights"][0] == 0
                    states, labels = z["teacher_states"][0], z["teacher_actions"][0]
            np.testing.assert_array_equal(states[:, 0], parent["teacher"][:, 0])
            obs = env.observation(states[:, :-1]).reshape(N * T, actor.obs_dim)
            histories.append(clone_round(actor, optimizer, obs, labels.reshape(N * T, 2)))
            checkpoint = folder / f"clone{r}.npz"
            save_actor(checkpoint, actor)
            freeze[str(checkpoint.relative_to(OUT))] = sha(checkpoint)
        np.savez_compressed(folder / "fits.npz", histories=np.stack(histories))
    write_json(OUT / "frozen.json", dict(protocol=sha(PROTOCOL), actors=freeze))


def restored_stall_parent(env):
    """Rebuild the seed-31 parent and Adam state, reusing gradients at fixed parameters."""
    before = env.controls
    seed = 31
    source = RECEIPT / f"seed{seed}"
    first = saved_first(seed)
    initial = capture(source / "initial.npz")
    actor = read_actor(source / "actor_initial.npz")
    optimizer = torch.optim.Adam(actor.parameters(), lr=3e-4)
    x, u = initial["states"], initial["actions"]
    scale = float(first["scale"])
    ref = state_features(env.tie_features(first["teacher"][:, 1:]), scale)
    roots = x[:, 0]
    changed = True
    for row in first["history"]:
        if changed:
            episode_gradient(env, actor, x, u, ref, scale)
        old = parameters_to_vector(actor.parameters()).detach()
        optimizer.step()
        direction = parameters_to_vector(actor.parameters()).detach() - old
        vector_to_parameters(old + row[-1] * direction, actor.parameters())
        changed = row[-1] > 0
        if changed:
            x, u = policy_rollout(env, actor, roots, T)
    with np.load(source / "actor_shared1.npz") as target:
        for key, tensor in actor.state_dict().items():
            np.testing.assert_array_equal(tensor.detach().numpy(), target[key])
    np.testing.assert_array_equal(x, first["states"])
    np.testing.assert_array_equal(u, first["actions"])
    assert env.controls - before == 2_076_800
    return actor, optimizer, x, u, scale


def rejected_directions(env):
    """Check the first and last round-2 proposals against the saved native trial scores."""
    actor, optimizer, x, u, scale = restored_stall_parent(env)
    roots = x[:, 0]

    with np.load(TEACHERS / "seed31/round2.npz") as z:
        ref = state_features(env.tie_features(z["teacher_states"][0, :, 1:]), scale)
        h = z["histories"][0]
    assert np.all(h[:, -1] == 0)
    base = episode_gradient(env, actor, x, u, ref, scale)
    grad = parameters_to_vector([p.grad for p in actor.parameters()]).detach().double()
    old = parameters_to_vector(actor.parameters()).detach()
    by_root, slopes = [], []
    for it in range(STEPS):
        optimizer.step()
        direction = parameters_to_vector(actor.parameters()).detach() - old
        if it in (0, STEPS - 1):
            slopes.append(grad.dot(direction.double()).item())
            costs = []
            for fraction in FRACTIONS:
                vector_to_parameters(old + fraction * direction, actor.parameters())
                path, _ = policy_rollout(env, actor, roots, T)
                lifted = state_features(env.tie_features(path[:, 1:]), scale)
                costs.append(-rot_rewards(lifted, ref).sum(axis=-1))
            costs = np.stack(costs)
            np.testing.assert_allclose(costs[:3].mean(axis=1), h[it, 1:4], rtol=0, atol=1e-10)
            np.testing.assert_allclose(base.mean(), h[it, 0], rtol=0, atol=1e-10)
            by_root.append(costs)
        # PyTorch attaches parameter storage to the supplied vector. Adam must
        # update a copy so the fixed incoming point survives the next proposal.
        vector_to_parameters(old.clone(), actor.parameters())
    np.savez_compressed(
        OUT / "rejected.npz",
        fractions=FRACTIONS,
        costs=by_root,
        incoming=base,
        adjoint_slope=slopes,
    )


def evaluate(env, replay):
    frozen = json.loads((OUT / "frozen.json").read_text())
    assert sha(PROTOCOL) == frozen["protocol"]
    for path, digest in frozen["actors"].items():
        assert sha(OUT / path) == digest
    roots = start_states(env, FRESH, N)
    previous = start_states(env, EVAL_FIRST, N)
    fresh_ids = {x.tobytes() for x in roots}
    assert len(fresh_ids) == N and fresh_ids.isdisjoint(x.tobytes() for x in previous)
    for seed in SEEDS:
        archive, source = RECEIPT / f"seed{seed}", TEACHERS / f"seed{seed}"
        train_starts = saved_first(seed)["states"][:, 0]
        assert fresh_ids.isdisjoint(x.tobytes() for x in train_starts)
        folder = OUT / f"seed{seed}"
        expected = json.loads((source / "freeze.json").read_text())["files"]
        for r in range(1, 5):
            rot_actor = archive / "actor_shared1.npz" if r == 1 else source / f"actor_task{r}.npz"
            if r > 1:
                assert sha(rot_actor) == expected[rot_actor.name]
            for arm, checkpoint in [("rot", rot_actor), ("clone", folder / f"clone{r}.npz")]:
                actor = read_actor(checkpoint)
                path, actions = policy_rollout(env, actor, roots, T)
                np.testing.assert_allclose(
                    -native(path, actions)[:, 0], env.rollout_cost(path[:, 1:], actions), atol=1e-10
                )
                np.savez_compressed(folder / f"eval_{arm}{r}.npz", states=path, actions=actions)
                if r == 4:
                    np.testing.assert_allclose(
                        rollout(replay, roots, actions), path, rtol=1e-7, atol=1e-7
                    )
        with np.load(TEACHERS / "evaluation" / f"{seed}_task4.npz") as previous_rot:
            np.testing.assert_array_equal(previous, previous_rot["states"][:, 0])
        path, actions = policy_rollout(env, read_actor(folder / "clone4.npz"), previous, T)
        np.savez_compressed(folder / "previous_clone4.npz", states=path, actions=actions)


def run():
    OUT.mkdir(exist_ok=True)
    if (OUT / "receipt.json").exists():
        raise FileExistsError(OUT / "receipt.json")
    start = perf_counter()
    env, replay = MeteredReacher(), MeteredReacher(nthread=1)
    if not (OUT / "frozen.json").exists():
        fit_clones(env)
    assert env.controls == 0
    rejected_directions(env)
    diagnostic_controls = env.controls
    assert diagnostic_controls == 2_198_400
    evaluate(env, replay)
    assert env.controls - diagnostic_controls == 86_400 and replay.controls == 19_200
    write_json(
        OUT / "receipt.json",
        dict(
            teaching=0,
            clone_fit_controls=0,
            optimizer_reconstruction=2_076_800,
            gradient=38_400,
            directional_rollouts=83_200,
            fresh_scoring=76_800,
            previous_scoring=9_600,
            tape_replay=replay.controls,
            completed_run_controls=env.controls + replay.controls,
            completed_invocation_seconds=perf_counter() - start,
        ),
    )


if __name__ == "__main__":
    run()
