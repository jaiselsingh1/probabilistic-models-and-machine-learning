"""Continue archived action cloning to a training-only plateau. Score one common teacher."""

import json
from time import perf_counter

import numpy as np
import torch

from scripts.gps_train import rollout, start_states
from src.gps.policy_step import policy_rollout

from ..common import MeteredReacher, T, teacher_bank, write_json
from ..confirm import RECEIPT, SEEDS, N, read_actor, save_actor, sha
from ..eta_check import OUT as TEACHERS
from ..eta_check import saved_first
from ..fit_check import FRESH, clone_round
from ..fit_check import OUT as FIT
from ..rebuild import capture, native
from .slopes import OUT, PROTOCOL


def restore_clone(seed, env):
    first = saved_first(seed)
    archive = RECEIPT / f"seed{seed}"
    source = TEACHERS / f"seed{seed}"
    actor = read_actor(archive / "actor_initial.npz")
    optimizer = torch.optim.Adam(actor.parameters(), lr=3e-4)
    bank_hashes = json.loads((source / "freeze.json").read_text())["files"]
    saved = np.load(FIT / f"seed{seed}/fits.npz")["histories"]
    for r in range(1, 5):
        if r == 1:
            states, commands = first["teacher"], first["teacher_actions"]
        else:
            path = source / f"round{r}.npz"
            assert sha(path) == bank_hashes[path.name]
            with np.load(path) as z:
                assert z["weights"][0] == 0
                states, commands = z["teacher_states"][0], z["teacher_actions"][0]
        obs = env.observation(states[:, :-1]).reshape(N * T, -1)
        labels = commands.reshape(N * T, 2)
        loss = clone_round(actor, optimizer, obs, labels)
        np.testing.assert_allclose(loss, saved[r - 1], rtol=0, atol=1e-9)
    with np.load(FIT / f"seed{seed}/clone4.npz") as z:
        for name, value in actor.state_dict().items():
            np.testing.assert_array_equal(value.detach().numpy(), z[name])
    return actor, optimizer, obs, labels


def train(seed, env):
    out = OUT / f"clone{seed}"
    out.mkdir(exist_ok=True)
    record = out / "freeze.json"
    if record.exists():
        info = json.loads(record.read_text())
        assert sha(PROTOCOL) == info["protocol"] and sha(out / "actor.npz") == info["actor"]
        return
    start = perf_counter()
    actor, optimizer, obs, labels = restore_clone(seed, env)
    progress = out / "training.pt"
    rows = []
    streak = 0
    confirm = False
    if progress.exists():
        prior = torch.load(progress, map_location="cpu", weights_only=True)
        assert prior["protocol"] == sha(PROTOCOL)
        actor.load_state_dict(prior["weights"])
        optimizer.load_state_dict(prior["optimizer"])
        rows, streak, confirm = prior["rows"], prior["streak"], prior["confirm"]
    while True:
        lr = optimizer.param_groups[0]["lr"]
        h = np.concatenate([clone_round(actor, optimizer, obs, labels) for _ in range(4)])
        before, after = np.sqrt([h[0, 0], h[-1, -2]])
        assert after <= before + 1e-9
        qualifies = before - after < 0.0002 and 1 - after / before < 0.01
        rows.append(
            [
                256 * len(rows) + 256,
                lr,
                float(before),
                float(after),
                int(np.count_nonzero(h[:, -1])),
                bool(qualifies),
                confirm,
            ]
        )
        extra = rows[-1][0]
        if confirm and qualifies:
            break
        if confirm:
            confirm = False
            streak = 0
        streak = streak + 1 if qualifies else 0
        if extra >= 1024 and streak >= 3:
            optimizer.param_groups[0]["lr"] = lr / 2
            confirm = True
        tmp = out / "training.tmp"
        torch.save(
            dict(
                protocol=sha(PROTOCOL),
                weights=actor.state_dict(),
                optimizer=optimizer.state_dict(),
                rows=rows,
                streak=streak,
                confirm=confirm,
            ),
            tmp,
        )
        tmp.replace(progress)
        if extra % 1024 == 0:
            print(
                f"seed {seed}, {extra} additional steps, train command RMSE {after:.6f}", flush=True
            )
    save_actor(out / "actor.npz", actor)
    write_json(
        record,
        dict(
            protocol=sha(PROTOCOL),
            actor=sha(out / "actor.npz"),
            blocks=rows,
            extra=extra,
            final_training_rmse=float(after),
            continuation_seconds=perf_counter() - start,
        ),
    )
    print(f"seed {seed} frozen, {extra} extra steps, train RMSE {after:.6f}", flush=True)


def score(env):
    receipt = OUT / "ceiling_receipt.json"
    if receipt.exists():
        return
    for seed in SEEDS:
        folder = OUT / f"clone{seed}"
        assert json.loads((folder / "freeze.json").read_text())["actor"] == sha(
            folder / "actor.npz"
        )
    roots = start_states(env, FRESH, N)
    replay = MeteredReacher(nthread=1)
    for seed in SEEDS:
        with np.load(FIT / f"seed{seed}/eval_clone4.npz") as z:
            np.testing.assert_array_equal(roots, z["states"][:, 0])
    start = perf_counter()
    file = OUT / "evaluation_teacher.npz"
    if file.exists():
        bank = capture(file)
        x, u, passes = bank["states"], bank["actions"], bank["passes"]
        teacher_controls = int(bank["controls"])
    else:
        x, u, passes, teacher_controls, _ = teacher_bank(env, roots, 70191)
        np.savez_compressed(file, states=x, actions=u, passes=passes, controls=teacher_controls)
    assert teacher_controls == int(passes.sum()) * 512 * T + N * T
    np.testing.assert_array_equal(x[:, 0], roots)
    np.testing.assert_allclose(rollout(replay, roots, u), x, atol=1e-7, rtol=1e-7)
    np.testing.assert_allclose(-native(x, u)[:, 0], env.rollout_cost(x[:, 1:], u), atol=1e-10)
    before = env.controls
    for seed in SEEDS:
        folder = OUT / f"clone{seed}"
        x, u = policy_rollout(env, read_actor(folder / "actor.npz"), roots, T)
        np.testing.assert_allclose(rollout(replay, roots, u), x, atol=1e-7, rtol=1e-7)
        np.testing.assert_allclose(-native(x, u)[:, 0], env.rollout_cost(x[:, 1:], u), atol=1e-10)
        np.savez_compressed(folder / "evaluation.npz", states=x, actions=u)
    assert (
        env.controls - before == len(SEEDS) * N * T and replay.controls == (len(SEEDS) + 1) * N * T
    )
    write_json(
        receipt,
        dict(
            protocol=sha(PROTOCOL),
            planner_seed=70191,
            first_reset=FRESH,
            teacher_search=int(passes.sum()) * 512 * T,
            teacher_enact=N * T,
            clone_train=0,
            clone_eval=env.controls - before,
            teacher_and_clone_replay=replay.controls,
            total=teacher_controls + env.controls - before + replay.controls,
            scoring_seconds=perf_counter() - start,
        ),
    )


if __name__ == "__main__":
    env = MeteredReacher()
    for seed in SEEDS:
        train(seed, env)
    assert env.controls == 0
    print("All clone checkpoints frozen. Scoring the common teacher.", flush=True)
    score(env)
