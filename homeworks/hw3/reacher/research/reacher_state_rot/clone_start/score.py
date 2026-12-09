"""Score frozen Reacher students and one matched whole-episode planner on fresh resets."""

from time import perf_counter

import numpy as np
import tyro

from scripts.gps_train import rollout, start_states
from src.gps.policy_step import policy_rollout
from src.trajopt.path_integral import PathIntegralOptimizer
from src.utils.config import load

from ..common import RAW, MeteredReacher, T, write_json
from ..confirm import SEEDS, read_actor, sha
from ..rebuild import capture, loads, native
from .fit import EXTENSION, MILESTONES, OUT, SPEC, fit_folder, teacher

FIRST, COUNT, BATCH = 92000, 512, 64
REFERENCE_BATCH = 16


def check_replay(env, replay, x, u):
    np.testing.assert_allclose(rollout(replay, x[:, 0], u), x, rtol=1e-7, atol=1e-7)
    np.testing.assert_allclose(
        -native(x, u)[:, 0], env.rollout_cost(x[:, 1:], u), rtol=0, atol=1e-10
    )


def score_students(env, replay, roots, extended):
    spec = EXTENSION if extended else SPEC
    for seed in SEEDS:
        folder = fit_folder(seed, extended)
        manifest = loads(folder / "freeze.json")
        for n in MILESTONES:
            path = folder / f"eval{n}.npz"
            weights = folder / f"actor{n}.npz"
            digest = manifest["checkpoints"][weights.name]
            assert sha(weights) == digest
            if path.exists():
                bank = capture(path)
                assert bank["checkpoint"].item() == digest and bank["spec"].item() == sha(spec)
                np.testing.assert_array_equal(bank["states"][:, 0], roots)
                continue
            before = env.controls + replay.controls
            actor = read_actor(weights)
            xs, us = [], []
            for batch in roots.reshape(-1, BATCH, roots.shape[-1]):
                x, u = policy_rollout(env, actor, batch, T)
                xs.append(x)
                us.append(u)
            x, u = np.concatenate(xs), np.concatenate(us)
            check_replay(env, replay, x, u)
            assert env.controls + replay.controls - before == 2 * len(roots) * T
            np.savez_compressed(path, states=x, actions=u, spec=sha(spec), checkpoint=digest)


def reference_chunk(env, replay, roots, first):
    """Checkpoint each completed reset, keeping one file per block of sixteen."""
    folder = OUT / "reference"
    folder.mkdir(exist_ok=True)
    dest = folder / f"{first}.npz"
    cfg = load("reacher").trajopt
    data = {k: [] for k in ("states", "actions", "passes", "best_cost", "wall")}
    if dest.exists():
        prev = capture(dest)
        assert prev["spec"].item() == sha(SPEC)
        np.testing.assert_array_equal(prev["states"][:, 0], roots[: len(prev["states"])])
        data = {k: list(prev[k]) for k in data}
    for i in range(len(data["passes"]), len(roots)):
        seed = int(np.random.SeedSequence([70191, first + i]).generate_state(1)[0])
        start = perf_counter()
        before = env.controls + replay.controls
        planner = PathIntegralOptimizer(env, seed=seed)
        u, info = planner.optimize(roots[i], T, cfg)
        if not info["converged"]:
            write_json(
                folder / f"unconverged_{first + i}.json",
                dict(reset=first + i, **info, controls=env.controls + replay.controls - before),
            )
            raise RuntimeError(f"Planner cap on reset {first + i}")
        x = rollout(env, roots[i : i + 1], u[None])
        check_replay(env, replay, x, u[None])
        np.testing.assert_allclose(info["score"], -native(x, u[None])[0, 0], atol=1e-10, rtol=0)
        assert env.controls + replay.controls - before == (info["passes"] * cfg.K + 2) * T
        for k, v in dict(
            states=x[0],
            actions=u,
            passes=info["passes"],
            best_cost=info["score"],
            wall=perf_counter() - start,
        ).items():
            data[k].append(v)
        tmp = dest.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **data, spec=sha(SPEC))
        tmp.replace(dest)
    return int(np.sum(data["passes"]))


def run(extended: bool = False):
    spec = EXTENSION if extended else SPEC
    for seed in SEEDS:
        folder = fit_folder(seed, extended)
        lock = loads(folder / "freeze.json")
        assert lock["spec"] == sha(spec) and lock["training"] == sha(folder / "training.npz")
        parent = RAW / "fit_followup" / f"clone{seed}" / "supervised.npz"
        assert sha(parent) == lock["parent"]
        for k, v in lock["checkpoints"].items():
            assert sha(folder / k) == v
        with np.load(folder / "actor0.npz") as copy, np.load(parent) as original:
            for name in original.files:
                np.testing.assert_array_equal(original[name], copy[name])
    receipt_path = (OUT / "extended" if extended else OUT) / "scoring.json"
    if receipt_path.exists():
        previous = loads(receipt_path)
        assert previous["spec"] == sha(spec)
        return
    start = perf_counter()
    env, replay = MeteredReacher(), MeteredReacher(nthread=1)
    roots = start_states(env, FIRST, COUNT)
    unique = {x.tobytes() for x in roots}
    assert len(unique) == COUNT
    for seed in SEEDS:
        assert unique.isdisjoint(x.tobytes() for x in teacher(seed)[0][:, 0])
    for previous, num in [(89100, 64), (89364, 64), (89500, 64), (100000, 64), (1700, 8)]:
        assert unique.isdisjoint(x.tobytes() for x in start_states(env, previous, num))
    score_students(env, replay, roots, extended)
    print("All student rollouts saved and independently replayed.", flush=True)
    student_controls = len(SEEDS) * len(MILESTONES) * COUNT * T
    if extended:
        write_json(
            receipt_path,
            dict(
                spec=sha(spec),
                student_rollouts=student_controls,
                student_replay=student_controls,
                total=2 * student_controls,
                execution_seconds=perf_counter() - start,
            ),
        )
        return
    passes = 0
    for i in range(0, COUNT, REFERENCE_BATCH):
        passes += reference_chunk(env, replay, roots[i : i + REFERENCE_BATCH], FIRST + i)
        print(
            f"Paired planner {i + REFERENCE_BATCH}/{COUNT} starts, {passes:,} search passes",
            flush=True,
        )
    solve_controls = passes * load("reacher").trajopt.K * T
    write_json(
        receipt_path,
        dict(
            spec=sha(SPEC),
            first=FIRST,
            count=COUNT,
            passes=passes,
            search=solve_controls,
            planner_enact=COUNT * T,
            planner_replay=COUNT * T,
            student_rollouts=student_controls,
            student_replay=student_controls,
            total=solve_controls + 2 * COUNT * T + 2 * student_controls,
            execution_seconds=perf_counter() - start,
        ),
    )


if __name__ == "__main__":
    tyro.cli(run)
