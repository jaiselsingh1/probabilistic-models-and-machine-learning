"""Check the Adam plateau with a full-batch supervised line search on the same labels."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from scripts.gps_train import rollout
from src.gps.policy_step import policy_rollout

from ..common import MeteredReacher, T, write_json
from ..confirm import SEEDS, N, read_actor, save_actor, sha
from ..eta_check import OUT as TEACHERS
from ..fit_check import OUT as FIT
from ..rebuild import native
from .slopes import OUT

SPEC = Path(__file__).with_name("CONVERGENCE_CHECK.md")


def backtrack(actor, loss):
    """Independent steepest-descent check after an early L-BFGS stop."""
    old = parameters_to_vector(actor.parameters()).detach()
    grad = parameters_to_vector([p.grad for p in actor.parameters()]).detach()
    with torch.no_grad():
        first = best = loss().sqrt().item()
        size = 0.0
        if grad.norm().item():
            direction = -grad / grad.norm()
            for exponent in range(3, -17, -1):
                trial = 0.01 * 2.0**exponent
                vector_to_parameters(old + trial * direction, actor.parameters())
                value = loss().sqrt().item()
                if value < best:
                    best, size = value, trial
            vector_to_parameters(
                old + size * direction if first - best > 1e-6 else old.clone(), actor.parameters()
            )
    return first - best


def extend(seed, env):
    folder = OUT / f"clone{seed}"
    freeze = folder / "supervised.json"
    if freeze.exists():
        info = json.loads(freeze.read_text())
        assert info["spec"] == sha(SPEC) and sha(folder / "supervised.npz") == info["checkpoint"]
        return
    start = perf_counter()
    adam = json.loads((folder / "freeze.json").read_text())
    assert sha(folder / "actor.npz") == adam["actor"]
    actor = read_actor(folder / "actor.npz").double()
    path = TEACHERS / f"seed{seed}/round4.npz"
    assert sha(path) == json.loads((path.parent / "freeze.json").read_text())["files"][path.name]
    with np.load(path) as z:
        assert z["weights"][0] == 0.0
        obs = env.observation(z["teacher_states"][0, :, :-1]).reshape(N * T, -1)
        labels = z["teacher_actions"][0].reshape(N * T, -1)
    x = torch.as_tensor(obs, dtype=torch.float32).double()
    y = torch.as_tensor(labels, dtype=torch.float32).double()

    def loss():
        return (actor(x) - y).square().mean()

    def make_opt():
        return torch.optim.LBFGS(
            actor.parameters(),
            lr=1.0,
            max_iter=32,
            max_eval=64,
            history_size=20,
            line_search_fn="strong_wolfe",
            tolerance_grad=1e-10,
            tolerance_change=1e-14,
        )

    opt = make_opt()

    def closure():
        opt.zero_grad(set_to_none=True)
        value = loss()
        value.backward()
        return value

    def gradmax():
        return max(p.grad.abs().max().item() for p in actor.parameters())

    start_rmse = closure().detach().sqrt().item()
    initial_grad = gradmax()
    first_param = next(actor.parameters())
    blocks, iterations, evals, streak = [], 0, 0, 0
    while True:
        first = loss().detach().sqrt().item()
        early = False
        gd_gain = None
        reps = 1 if not blocks else 8
        for _ in range(reps):
            state = opt.state[first_param]
            n = state.get("n_iter", 0)
            e = state.get("func_evals", 0)
            opt.step(closure)
            ran = state["n_iter"] - n
            iterations += ran
            evals += state["func_evals"] - e
            if ran < 32:
                closure()
                gd_gain = backtrack(actor, loss) if gradmax() >= 1e-8 else 0.0
                if gd_gain <= 1e-6:
                    early = True
                    break
                opt = make_opt()
        after = closure().detach().sqrt().item()
        good = first - after < 0.0002 and 1 - after / first < 0.01
        streak = streak + 1 if good and reps == 8 else 0
        blocks.append(
            dict(
                iterations=iterations,
                closure_evals=evals,
                initial=first,
                final=after,
                gradmax=gradmax(),
                gd_gain=gd_gain,
            )
        )
        write_json(folder / "supervised_progress.json", blocks)
        print(f"seed {seed}, L-BFGS {iterations} steps, command RMSE {after:.6f}", flush=True)
        if early or streak >= 3:
            break
    end_grad = gradmax()
    with torch.no_grad():
        float64_actions = actor(x).numpy()
        actor.float()
        served = actor.act(obs)
    cast_rmse = float(np.sqrt(np.mean((served - float64_actions) ** 2)))
    served_rmse = float(np.sqrt(np.mean((served - labels) ** 2)))
    assert cast_rmse < 1e-5 and abs(after - served_rmse) < 1e-5
    dest = folder / "supervised.npz"
    save_actor(dest, actor)
    write_json(
        freeze,
        dict(
            spec=sha(SPEC),
            checkpoint=sha(dest),
            initial=start_rmse,
            initial_grad=initial_grad,
            final=after,
            final_grad=end_grad,
            deployed_rmse=served_rmse,
            cast_action_rmse=cast_rmse,
            iterations=iterations,
            reason="line search and gradient check" if early else "three training-loss blocks",
            seconds=perf_counter() - start,
            blocks=blocks,
        ),
    )


def run():
    env = MeteredReacher()
    for seed in SEEDS:
        extend(seed, env)
    assert env.controls == 0
    receipt = OUT / "supervised_receipt.json"
    if receipt.exists():
        return
    replay = MeteredReacher(nthread=1)
    for seed in SEEDS:
        folder = OUT / f"clone{seed}"
        file = folder / "supervised.npz"
        assert sha(file) == json.loads((folder / "supervised.json").read_text())["checkpoint"]
        with np.load(FIT / f"seed{seed}/eval_clone4.npz") as z:
            roots = z["states"][:, 0]
        x, u = policy_rollout(env, read_actor(file), roots, T)
        np.testing.assert_allclose(rollout(replay, roots, u), x, atol=1e-7, rtol=1e-7)
        np.testing.assert_allclose(-native(x, u)[:, 0], env.rollout_cost(x[:, 1:], u), atol=1e-10)
        np.savez_compressed(folder / "supervised_eval.npz", states=x, actions=u)
    assert env.controls == replay.controls == len(SEEDS) * N * T
    write_json(
        receipt, dict(spec=sha(SPEC), training=0, scoring=env.controls, replay=replay.controls)
    )


if __name__ == "__main__":
    run()
