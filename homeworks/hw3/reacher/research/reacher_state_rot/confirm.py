"""Locked Reacher confirmation. Train every checkpoint before opening the scoring roster."""

import copy
import hashlib
import json
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Literal

import numpy as np
import torch
import tyro

from scripts.cli import CLI_MARKERS
from scripts.gps_train import rollout, start_states
from src.gps.coupling import state_tie
from src.gps.episode_step import EpisodePolicyStep
from src.gps.policy_step import policy_rollout
from src.trajopt.path_integral import PathIntegralOptimizer, SequenceSearch
from src.utils.config import load

from .common import RAW, MeteredReacher, T, new_actor, scale_from_training, teacher_bank, write_json

SEEDS = {31: 41000, 53: 42000, 79: 43000}
N = 64
STEPS = 64
ARMS = ("task", "feedback")
RECEIPT = RAW / "confirmation"
RegisteredSeed = tyro.extras.literal_type_from_choices(SEEDS)


@dataclass(frozen=True)
class ConfirmationOptions:
    phase: tyro.conf.Positional[Literal["train", "score"]]
    # Train one registered seed. By default the training phase runs all three.
    seed: RegisteredSeed | None = None
    # Use a fresh directory for training, then pass the same directory for scoring.
    out: Path = RECEIPT


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Ledger:
    def __init__(self, env):
        self.env = env
        self.data = defaultdict(lambda: [0, 0.0])

    @contextmanager
    def charge(self, arm, r, stage):
        old = self.env.controls
        t = perf_counter()
        yield
        item = self.data[f"{arm}/{r}/{stage}"]
        item[0] += self.env.controls - old
        item[1] += perf_counter() - t


def save_actor(path, actor):
    np.savez_compressed(
        path, **{k: v.detach().cpu().numpy() for k, v in actor.state_dict().items()}
    )


def read_actor(path):
    actor = new_actor(0)
    with np.load(path) as d:
        actor.load_state_dict({k: torch.from_numpy(d[k]) for k in d.files})
    return actor


def paired_solve(env, ledger, roots, r, seed, previous, incoming, old_path, scale):
    """Same samples, useful passes and native controls for both actual teachers."""
    cfg = load("reacher").trajopt
    n = len(roots)
    actions = {a: np.empty_like(previous[a]) for a in ARMS}
    passes = []
    scores = []
    cf = {}
    for i, root in enumerate(roots):
        key = int(np.random.SeedSequence([seed, r, i, 20261]).generate_state(1)[0])
        priors = {"task": None, "feedback": state_tie(env, incoming["feedback"][i], 1.0, scale)}
        if i == 0:
            priors["oldref"] = state_tie(env, old_path[i], 1.0, scale)
        searches = {
            a: SequenceSearch(
                PathIntegralOptimizer(env, seed=key),
                root,
                T,
                cfg,
                pr,
                previous[a if a in ARMS else "feedback"][i],
            )
            for a, pr in priors.items()
        }
        for _ in range(cfg.max_passes):
            for a, obj in searches.items():
                with ledger.charge(a, r, "search"):
                    obj.advance()
            if all(obj.converged for obj in searches.values()):
                break
        if not all(obj.converged for obj in searches.values()):
            raise RuntimeError(f"unconverged paired teacher: seed={seed}, r={r}, root={i}")
        passes.append(searches["task"].passes)
        scores.append([searches[a].best_score for a in ARMS])
        for a in ARMS:
            actions[a][i] = searches[a].best_U
        if i == 0:
            with ledger.charge("oldref", r, "replay"):
                old_u = searches["oldref"].best_U[None]
                cf = dict(
                    old_teacher=rollout(env, roots[:1], old_u),
                    old_actions=old_u,
                    old_reference=old_path[:1],
                    new_reference=incoming["feedback"][:1],
                )
        if (i + 1) % 16 == 0:
            print(f"seed {seed} round {r} teacher roots {i + 1}/{n}", flush=True)
    xs = {}
    for a in ARMS:
        with ledger.charge(a, r, "teacher_replay"):
            xs[a] = rollout(env, roots, actions[a])
    return xs, actions, np.array(passes), np.asarray(scores), cf


def train(seed: int, receipt: Path = RECEIPT):
    folder = receipt / f"seed{seed}"
    if (folder / "train_hashes.json").exists():
        raise FileExistsError(folder)
    folder.mkdir(parents=True, exist_ok=True)
    env = MeteredReacher()
    ledger = Ledger(env)
    t0 = perf_counter()
    roots = start_states(env, SEEDS[seed], N)
    with ledger.charge("shared", 1, "search_and_teacher_replay"):
        tx, tu, passes, _, _ = teacher_bank(env, roots, seed)
    scale = scale_from_training(env, tx)
    actor = new_actor(seed)
    actor.set_normalizer(env.observation(tx))
    save_actor(folder / "actor_initial.npz", actor)
    with ledger.charge("shared", 0, "initial_train_rollout"):
        init_x, init_u = policy_rollout(env, actor, roots, T)
    np.savez_compressed(folder / "initial.npz", states=init_x, actions=init_u)
    step = EpisodePolicyStep(env, actor, scale)
    with ledger.charge("shared", 1, "fit"):
        h, x, u = step.update(tx, STEPS)
    save_actor(folder / "actor_shared1.npz", actor)
    np.savez_compressed(
        folder / "shared1.npz",
        teacher=tx,
        teacher_actions=tu,
        states=x,
        actions=u,
        passes=passes,
        history=h,
        scale=scale,
        model_score=env.rollout_cost(tx[:, 1:], tu),
    )
    steps = {}
    for a in ARMS:
        steps[a] = EpisodePolicyStep(env, copy.deepcopy(actor), scale)
        steps[a].optimizer.load_state_dict(copy.deepcopy(step.optimizer.state_dict()))
    previous = {a: tu for a in ARMS}
    incoming = {a: x for a in ARMS}
    old_path = init_x
    print(f"seed {seed} shared update frozen after {perf_counter() - t0:.1f} s", flush=True)
    for r in (2, 3, 4):
        txs, us, p, s, cf = paired_solve(
            env, ledger, roots, r, seed, previous, incoming, old_path, scale
        )
        old_path = incoming["feedback"]
        for j, a in enumerate(ARMS):
            solver = steps[a]
            with ledger.charge(a, r, "fit"):
                h, x, u = solver.update(txs[a], STEPS)
            np.savez_compressed(
                folder / f"{a}{r}.npz",
                teacher=txs[a],
                teacher_actions=us[a],
                states=x,
                actions=u,
                passes=p,
                history=h,
                scale=scale,
                model_score=s[:, j],
            )
            save_actor(folder / f"actor_{a}{r}.npz", solver.policy)
            incoming[a] = x
            previous[a] = us[a]
        np.savez_compressed(folder / f"oldref{r}.npz", **cf)
        assert ledger.data[f"task/{r}/search"][0] == ledger.data[f"feedback/{r}/search"][0]
        print(f"seed {seed} round {r} frozen after {perf_counter() - t0:.1f} s", flush=True)
    assert sum(v[0] for v in ledger.data.values()) == env.controls
    write_json(
        folder / "train_ledger.json",
        dict(
            stages=ledger.data,
            controls=env.controls,
            wall=perf_counter() - t0,
            scale=scale,
            seed=seed,
            start=SEEDS[seed],
        ),
    )
    write_json(folder / "train_hashes.json", {p.name: sha(p) for p in sorted(folder.glob("*.npz"))})


def score(receipt: Path = RECEIPT):
    if (receipt / "scoring.json").exists():
        raise FileExistsError("scoring already complete")
    # Check every frozen artifact before the first confirmation reset is generated.
    for seed in SEEDS:
        folder = receipt / f"seed{seed}"
        hashes = json.loads((folder / "train_hashes.json").read_text())
        for name, value in hashes.items():
            if sha(folder / name) != value:
                raise ValueError(f"changed after freeze: {name}")
    t0 = perf_counter()
    env = MeteredReacher()
    check = MeteredReacher(nthread=1)
    roots = start_states(env, 89100, N)
    tx, tu, p, cc, ts = teacher_bank(env, roots, 70191)
    z = np.zeros_like(tu)
    zx = rollout(env, roots, z)
    np.savez_compressed(
        receipt / "reference.npz",
        roots=roots,
        teacher=tx,
        teacher_actions=tu,
        passes=p,
        zero=zx,
        zero_actions=z,
    )
    ledger = {}
    for seed in SEEDS:
        folder = receipt / f"seed{seed}"
        for name in ["initial", "shared1"] + [f"{a}{r}" for r in (2, 3, 4) for a in ARMS]:
            actor = read_actor(folder / f"actor_{name}.npz")
            before = env.controls
            ti = perf_counter()
            x, u = policy_rollout(env, actor, roots, T)
            path = folder / f"eval_{name}.npz"
            np.savez_compressed(path, states=x, actions=u)
            eval_s = perf_counter() - ti
            ti = perf_counter()
            start_check = check.controls
            with np.load(path) as raw:
                loaded = read_actor(folder / f"actor_{name}.npz")
                xr, ur = policy_rollout(check, loaded, roots, T)
                np.testing.assert_array_equal(xr, raw["states"])
                np.testing.assert_array_equal(ur, raw["actions"])
                # Independent open-loop tape replay from each raw reset.
                xt = rollout(check, roots, raw["actions"])
                err = float(np.max(np.abs(xt - raw["states"])))
                np.testing.assert_allclose(xt, raw["states"], rtol=1e-7, atol=1e-7)
            ledger[f"{seed}/{name}"] = dict(
                controls=env.controls - before,
                seconds=eval_s,
                replay_controls=check.controls - start_check,
                replay_seconds=perf_counter() - ti,
                actor_exact=True,
                tape_max_error=err,
            )
    write_json(
        receipt / "scoring.json",
        dict(
            entries=ledger,
            teacher_controls=cc,
            teacher_seconds=ts,
            zero_controls=N * T,
            controls=env.controls + check.controls,
            wall=perf_counter() - t0,
        ),
    )
    print("all standalone checkpoint and action replays passed", flush=True)


def main(argv: list[str] | None = None) -> None:
    options = tyro.cli(ConfirmationOptions, args=argv, description=__doc__, config=CLI_MARKERS)
    if options.phase == "score":
        score(options.out)
    else:
        seeds = SEEDS if options.seed is None else (options.seed,)
        for seed in seeds:
            train(seed, options.out)


if __name__ == "__main__":
    main()
