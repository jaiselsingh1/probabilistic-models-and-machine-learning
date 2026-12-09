"""Fit and score the paired Reacher students after the teacher weight is frozen."""

import copy
import json
from time import perf_counter

import numpy as np

from scripts.gps_train import rollout, start_states
from src.gps.episode_step import EpisodePolicyStep
from src.gps.policy_step import policy_rollout

from .common import MeteredReacher, T, write_json
from .confirm import ARMS, RECEIPT, SEEDS, STEPS, N, read_actor, save_actor, sha
from .eta_check import CFG, OUT, PROTOCOL, saved_first, solve_group

EVAL_FIRST = 89364
FIT_CONTROLS = N * T * (1 + STEPS * (12 + 3))


def selection():
    result = json.loads((OUT / "selection.json").read_text())
    if sha(PROTOCOL) != result["protocol_sha256"]:
        raise ValueError("registered protocol changed after selection")
    for name, digest in result["banks"].items():
        if sha(OUT / name) != digest:
            raise ValueError(f"changed calibration bank {name}")
    return result


def restore_first_fit(seed, env, parent):
    """Archive has the parent weights. Reproduce its Adam moments using the genuine first fit."""
    directory = RECEIPT / f"seed{seed}"
    actor = read_actor(directory / "actor_initial.npz")
    step = EpisodePolicyStep(env, actor, float(parent["scale"]))
    initial = env.controls
    history, x, u = step.update(parent["teacher"], STEPS)
    assert env.controls - initial == FIT_CONTROLS
    with np.load(directory / "actor_shared1.npz") as expected:
        for name, tensor in actor.state_dict().items():
            np.testing.assert_array_equal(tensor.detach().numpy(), expected[name], err_msg=name)
    np.testing.assert_array_equal(u, parent["actions"])
    np.testing.assert_array_equal(x, parent["states"])
    np.testing.assert_allclose(history, parent["history"], rtol=1e-10, atol=1e-12)
    return step


def train_seed(seed, eta):
    folder = OUT / f"seed{seed}"
    folder.mkdir(exist_ok=True)
    freeze = folder / "freeze.json"
    if freeze.exists():
        raise FileExistsError(freeze)
    parent = saved_first(seed)
    env = MeteredReacher()
    t0 = perf_counter()
    first = restore_first_fit(seed, env, parent)
    restored_seconds = perf_counter() - t0
    print(f"seed {seed}: shared checkpoint, commands and states reproduced exactly", flush=True)
    steps = [first, EpisodePolicyStep(env, copy.deepcopy(first.policy), float(parent["scale"]))]
    steps[1].optimizer.load_state_dict(copy.deepcopy(first.optimizer.state_dict()))
    previous = [parent["teacher_actions"], parent["teacher_actions"]]
    incoming = parent["states"]
    weights = np.array([0.0, eta])
    records = []
    for r in (2, 3, 4):
        before, start = env.controls, perf_counter()
        rows = []
        for i in range(N):
            rows.append(
                solve_group(
                    env,
                    [plans[i] for plans in previous],
                    incoming[i],
                    float(parent["scale"]),
                    weights,
                    key=[seed, r, i, 20261208, 1],
                )
            )
            if (i + 1) % 16 == 0:
                print(f"seed {seed} round {r}: teacher {i + 1}/{N}", flush=True)
        xs, us, costs, gaps, objectives = [
            np.stack([row[k] for row in rows], axis=1) for k in range(5)
        ]
        passes = np.array([row[-1] for row in rows])
        search_and_replay = int(T * (CFG.K * passes.sum() + N))
        assert env.controls - before == len(ARMS) * search_and_replay
        history, student_x, student_u = [], [], []
        for arm, step, targets in zip(ARMS, steps, xs, strict=True):
            fit_start = env.controls
            h, x, u = step.update(targets, STEPS)
            assert env.controls - fit_start == FIT_CONTROLS
            history.append(h)
            student_x.append(x)
            student_u.append(u)
            save_actor(folder / f"actor_{arm}{r}.npz", step.policy)
        np.savez_compressed(
            folder / f"round{r}.npz",
            weights=weights,
            passes=passes,
            scale=parent["scale"],
            incoming_reference=incoming,
            teacher_states=xs,
            teacher_actions=us,
            costs=costs,
            gaps=gaps,
            objectives=objectives,
            histories=history,
            student_states=student_x,
            student_actions=student_u,
        )
        previous, incoming = us, student_x[1]
        records.append(
            dict(
                round=r,
                planning_per_arm=search_and_replay - N * T,
                teacher_replay_per_arm=N * T,
                fit_per_arm=FIT_CONTROLS,
                seconds_both=perf_counter() - start,
            )
        )
        print(
            f"seed {seed} round {r}: accepted {[int((h[:, -1] > 0).sum()) for h in history]} "
            f"of {STEPS} steps per arm",
            flush=True,
        )
    assert env.controls == FIT_CONTROLS + 2 * sum(
        row["planning_per_arm"] + row["teacher_replay_per_arm"] + row["fit_per_arm"]
        for row in records
    )
    write_json(
        freeze,
        dict(
            seed=seed,
            eta=eta,
            selection_sha256=sha(OUT / "selection.json"),
            restore_controls=FIT_CONTROLS,
            restore_seconds=restored_seconds,
            rounds=records,
            native_controls=env.controls,
            seconds=perf_counter() - t0,
            files={p.name: sha(p) for p in sorted(folder.glob("*.npz"))},
        ),
    )


def score(result):
    score_manifest = OUT / "scores.json"
    if score_manifest.exists():
        raise FileExistsError(score_manifest)
    start = perf_counter()
    checkpoints = {}
    for seed in SEEDS:
        saved_first(seed)
        old = RECEIPT / f"seed{seed}"
        if result["eta"] is None:
            folder = old
            hashes = json.loads((old / "train_hashes.json").read_text())
        else:
            folder = OUT / f"seed{seed}"
            frozen = json.loads((folder / "freeze.json").read_text())
            if frozen["selection_sha256"] != sha(OUT / "selection.json"):
                raise ValueError(f"selection mismatch for seed {seed}")
            hashes = frozen["files"]
        checkpoints[seed, "parent"] = old / "actor_shared1.npz"
        for arm in ARMS:
            for r in (2, 3, 4):
                name = f"actor_{arm}{r}.npz"
                if sha(folder / name) != hashes[name]:
                    raise ValueError(f"changed checkpoint {folder / name}")
                checkpoints[seed, f"{arm}{r}"] = folder / name
    # Only now open the new scoring roster. Replays use an independent single-thread simulator.
    env, replay = MeteredReacher(), MeteredReacher(nthread=1)
    roots = start_states(env, EVAL_FIRST, N)
    out = OUT / "evaluation"
    out.mkdir(exist_ok=True)
    manifest = {}
    for (seed, label), checkpoint in checkpoints.items():
        x, u = policy_rollout(env, read_actor(checkpoint), roots, T)
        tape = rollout(replay, roots, u)
        np.testing.assert_allclose(tape, x, rtol=1e-7, atol=1e-7)
        cost = env.running_cost(x[:, 1:], u)
        np.testing.assert_allclose(
            cost.sum(axis=1), env.rollout_cost(tape[:, 1:], u), rtol=1e-7, atol=1e-7
        )
        path = out / f"{seed}_{label}.npz"
        np.savez_compressed(
            path,
            reset_seeds=np.arange(EVAL_FIRST, EVAL_FIRST + N),
            states=x,
            actions=u,
            step_costs=cost,
        )
        manifest[path.name] = dict(
            checkpoint_sha256=sha(checkpoint),
            trace_sha256=sha(path),
            max_state_error=float(abs(tape - x).max()),
        )
    assert env.controls == replay.controls == len(checkpoints) * N * T
    write_json(
        score_manifest,
        dict(
            controls=env.controls,
            replay_controls=replay.controls,
            seconds=perf_counter() - start,
            selection_sha256=sha(OUT / "selection.json"),
            traces=manifest,
        ),
    )
    print(f"{len(checkpoints)} policies scored on {N} fresh paired resets and replayed", flush=True)


def run():
    result = selection()
    if result["eta"] is not None:
        for seed in SEEDS:
            if not (OUT / f"seed{seed}" / "freeze.json").exists():
                train_seed(seed, result["eta"])
    score(result)


if __name__ == "__main__":
    run()
