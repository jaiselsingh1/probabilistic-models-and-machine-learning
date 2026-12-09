"""Record the actual 512 candidates without changing the trajectory optimizer."""

from pathlib import Path
from time import perf_counter

import numpy as np

from scripts.gps_train import rollout
from src.gps.coupling import state_tie
from src.trajopt.path_integral import PathIntegralOptimizer, SequenceSearch

from ..common import RAW, MeteredReacher, T, write_json
from ..confirm import SEEDS, sha
from ..eta_check import CAL_ROOTS, CFG, saved_first
from ..eta_check import OUT as ORIGINAL

HERE = Path(__file__).resolve().parent
DATA = RAW / "planner_weight"
REPEATS = 8


class RecordingOptimizer(PathIntegralOptimizer):
    """Observe the native cost, ROT score and weights in the production pass."""

    def __init__(self, env, seed, reference, scale, eta):
        super().__init__(env, seed)
        self.score_distance = state_tie(env, reference, 1.0, scale)
        self.eta = eta
        self.records = []
        self.observed = None

    def penalty(self, states, actions):
        distance = self.score_distance(states, actions)
        final = states[:, -1]
        angle = final[:, 2]
        tip_error = self.env.tip_distance(final)
        goal_radius = np.linalg.norm(final[:, 3:5], axis=1)
        # This open target disk excludes both singular circles of the two-link arm.
        target_neighborhood = np.minimum(goal_radius - 0.01, 0.21 - goal_radius)
        branch = np.sign(np.sin(angle)).astype(np.int8)
        inside = tip_error < target_neighborhood
        self.observed = (self.env.last_cost, distance, branch, inside)
        return self.eta * distance

    def _weights(self, scores, lam, ess_fraction):
        weights, temperature = super()._weights(scores, lam, ess_fraction)
        j, d, branch, inside = self.observed
        np.testing.assert_array_equal(scores, j + self.eta * d)
        self.records.append((j, d, weights.copy(), branch, inside, temperature))
        return weights, temperature


class RecordedReacher(MeteredReacher):
    def batch_rollout(self, initial_state, action_sequences):
        states, self.last_cost = super().batch_rollout(initial_state, action_sequences)
        return states, self.last_cost


def search_seed(key):
    return int(np.random.SeedSequence(key).generate_state(1)[0])


def save(path, **arrays):
    temp = path.with_suffix(".tmp.npz")
    np.savez_compressed(temp, **arrays)
    temp.replace(path)


def record_root(env, seed, index, parent, expected):
    path = DATA / f"seed{seed}" / f"start{index:02d}.npz"
    if path.exists():
        return
    before, start = env.controls, perf_counter()
    reference, initial = parent["states"][index], parent["teacher_actions"][index]
    root, scale = reference[0], float(parent["scale"])
    key = search_seed([seed, 2, index, 20261208, 1])
    searches = []
    for eta in (0.0, 4.0):
        opt = RecordingOptimizer(env, key, reference, scale, eta)
        searches.append(SequenceSearch(opt, root, T, CFG, opt.penalty, initial))
    for num in range(1, CFG.max_passes + 1):
        for search in searches:
            search.advance()
        if num == 1:
            updated = searches[0].U.copy()
        if all(s.converged for s in searches):
            break
    assert num == expected["passes"][index]
    commands = np.stack([s.best_U for s in searches])
    np.testing.assert_array_equal(commands, expected["teacher_actions"][:, index])
    states = rollout(env, np.broadcast_to(root, (2, len(root))), commands)
    np.testing.assert_array_equal(states, expected["teacher_states"][:, index])
    np.testing.assert_allclose(
        env.rollout_cost(states[:, 1:], commands), expected["costs"][:, index], rtol=0, atol=1e-12
    )
    keys = ["cost", "distance", "weight", "branch", "near_target", "temperature"]
    arrays = {}
    for col, name in enumerate(keys):
        arrays[name] = np.stack([[row[col] for row in s.solver.records] for s in searches])
    assert env.controls - before == 2 * (CFG.K * num + 1) * T
    save(
        path,
        **arrays,
        updated_nominal=updated,
        student_branch=np.sign(np.sin(reference[-1, 2])),
        self_score=state_tie(env, reference, 1.0, scale)(reference[None, 1:], None)[0],
        controls=env.controls - before,
        replay_controls=2 * T,
        seconds=perf_counter() - start,
        source_seed=key,
        best_tapes=commands,
    )


def fresh_batches(env, seed, index, parent):
    path = DATA / f"seed{seed}" / f"fresh{index:02d}.npz"
    if path.exists():
        return
    before, start = env.controls, perf_counter()
    reference = parent["states"][index]
    with np.load(path.with_name(f"start{index:02d}.npz")) as original:
        updated = original["updated_nominal"]
    out = []
    for nominal in (parent["teacher_actions"][index], updated):
        batches = []
        for rep in range(REPEATS):
            key = search_seed([seed, 2, index, 20261209, rep])
            opt = RecordingOptimizer(env, key, reference, float(parent["scale"]), 0)
            opt._pass(
                reference[0], nominal, CFG.K, CFG.noise_sigma, opt.penalty, None, CFG.ess_fraction
            )
            batches.append(opt.records[0][:2])
        out.append(batches)
    costs, distances = np.asarray(out).transpose(2, 0, 1, 3)
    assert env.controls - before == 2 * REPEATS * CFG.K * T
    save(
        path,
        cost=costs,
        distance=distances,
        controls=env.controls - before,
        seconds=perf_counter() - start,
    )


def main():
    DATA.mkdir(exist_ok=True)
    env = RecordedReacher()
    for seed in SEEDS:
        (DATA / f"seed{seed}").mkdir(exist_ok=True)
        parent = saved_first(seed)
        with np.load(ORIGINAL / f"seed{seed}" / "round2.npz") as original:
            expected = {
                k: original[k] for k in ("teacher_actions", "teacher_states", "passes", "costs")
            }
        for i in range(len(parent["states"])):
            record_root(env, seed, i, parent, expected)
            if i in CAL_ROOTS or (seed == 53 and i == 59):
                fresh_batches(env, seed, i, parent)
            if (i + 1) % 8 == 0:
                print(f"lineage {seed}, {i + 1}/64 starts", flush=True)
    entries = {}
    for path in sorted(DATA.glob("seed*/*.npz")):
        with np.load(path) as z:
            entries[str(path.relative_to(DATA))] = dict(
                controls=int(z["controls"]), seconds=float(z["seconds"]), sha256=sha(path)
            )
    write_json(
        DATA / "recording.json",
        dict(
            files=entries,
            original_round=2,
            round_hashes={str(s): sha(ORIGINAL / f"seed{s}" / "round2.npz") for s in SEEDS},
            protocol=sha(HERE / "DERIVATION.md"),
        ),
    )


if __name__ == "__main__":
    main()
