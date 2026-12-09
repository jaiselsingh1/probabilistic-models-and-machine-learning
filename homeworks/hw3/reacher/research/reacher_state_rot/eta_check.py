"""Calibrate the teacher weight on shared training parents and matched native searches."""

from pathlib import Path
from time import perf_counter

import numpy as np

from scripts.gps_train import rollout
from src.gps.coupling import state_tie
from src.trajopt.path_integral import PathIntegralOptimizer, SequenceSearch
from src.utils.config import load

from .common import RAW, MeteredReacher, T, distance, write_json
from .confirm import RECEIPT, SEEDS, sha

OUT = RAW / "eta_check"
PROTOCOL = Path(__file__).with_name("ETA_CHECK.md")
GRID = np.array([0, 0.25, 1, 4, 16, 64], dtype=float)
CAL_ROOTS = [3, 19, 35, 51]
CFG = load("reacher").trajopt


def saved_first(seed):
    import json

    folder = RECEIPT / f"seed{seed}"
    hashes = json.loads((folder / "train_hashes.json").read_text())
    for name in ("shared1.npz", "actor_initial.npz", "actor_shared1.npz"):
        if sha(folder / name) != hashes[name]:
            raise ValueError(f"archived parent changed: {folder / name}")
    with np.load(folder / "shared1.npz") as raw:
        return dict(raw)


def solve_group(env, plans, reference, scale, weights, *, key):
    """One reset, one shared noise stream, equal passes, each arm's own nominal sequence."""
    root = reference[0]
    seed = int(np.random.SeedSequence(key).generate_state(1)[0])
    before = env.controls
    searches = [
        SequenceSearch(
            PathIntegralOptimizer(env, seed),
            root,
            T,
            CFG,
            state_tie(env, reference, eta, scale) if eta else None,
            plan,
        )
        for eta, plan in zip(weights, plans, strict=True)
    ]
    for passes in range(1, CFG.max_passes + 1):
        for search in searches:
            search.advance()
        if all(search.converged for search in searches):
            break
    else:
        raise RuntimeError(f"teacher did not converge: {key}, {weights}, {CFG.max_passes} passes")
    controls = np.stack([s.best_U for s in searches])
    paths = rollout(env, np.repeat(root[None], len(weights), axis=0), controls)
    costs = env.rollout_cost(paths[:, 1:], controls)
    gaps = distance(env, reference, paths, scale)
    objectives = np.array([s.best_score for s in searches])
    residual = abs(objectives - costs - weights * gaps)
    # Sinkhorn's row-mass stopping tolerance is 1e-4. Batching can change its last iteration.
    if np.any(residual > 1e-8 + 1e-4 * weights):
        raise ValueError(f"replayed objective mismatch: {key}, {residual}")
    assert env.controls - before == len(weights) * (CFG.K * passes + 1) * T
    return paths, controls, costs, gaps, objectives, passes


def select_weight(costs, gaps):
    """Arrays are indexed by seed, training reset and weight."""
    j, d = costs.mean(axis=1), gaps.mean(axis=1)
    increases, reductions = j / j[:, :1] - 1, 1 - d / d[:, :1]
    eligible = (increases <= 0.05).all(axis=0) & (reductions > 0).all(axis=0) & (GRID > 0)
    candidates = np.flatnonzero(eligible)
    chosen = None
    if len(candidates):
        best = candidates[np.argmax(np.median(reductions[:, candidates], axis=0))]
        chosen = float(GRID[best])
    return chosen, increases, reductions


def calibrate():
    choice = OUT / "selection.json"
    if choice.exists():
        raise FileExistsError(choice)
    OUT.mkdir(parents=True, exist_ok=True)
    env = MeteredReacher()
    start = perf_counter()
    all_costs, all_gaps = [], []
    for seed in SEEDS:
        parent = saved_first(seed)
        rows = []
        for i in CAL_ROOTS:
            row = solve_group(
                env,
                [parent["teacher_actions"][i]] * len(GRID),
                parent["states"][i],
                float(parent["scale"]),
                GRID,
                key=[seed, 2, i, 20261208, 0],
            )
            rows.append(row)
            print(f"calibration seed {seed} root {i}: {row[-1]} passes per weight", flush=True)
        xs, us, costs, gaps, objectives, passes = map(np.stack, zip(*rows, strict=True))
        all_costs.append(costs)
        all_gaps.append(gaps)
        np.savez_compressed(
            OUT / f"calibration_{seed}.npz",
            indices=CAL_ROOTS,
            weights=GRID,
            states=xs,
            actions=us,
            costs=costs,
            gaps=gaps,
            objectives=objectives,
            passes=passes,
        )
    chosen, increases, reductions = select_weight(np.array(all_costs), np.array(all_gaps))
    write_json(
        choice,
        dict(
            eta=chosen,
            grid=GRID.tolist(),
            seeds=list(SEEDS),
            indices=CAL_ROOTS,
            relative_cost_increase=increases.tolist(),
            relative_distance_reduction=reductions.tolist(),
            controls=env.controls,
            seconds=perf_counter() - start,
            protocol_sha256=sha(PROTOCOL),
            banks={p.name: sha(p) for p in sorted(OUT.glob("calibration_*.npz"))},
        ),
    )
    print(f"frozen training-only selection: eta={chosen}; {env.controls:,} controls", flush=True)


if __name__ == "__main__":
    calibrate()
