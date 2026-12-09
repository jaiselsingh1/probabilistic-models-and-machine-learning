"""Test the published self-projection requirement using the actual student fit."""

import numpy as np
import torch
from torch.nn.utils import parameters_to_vector

from src.gps.episode_step import DYNAMIC, EpisodePolicyStep, native_jacobians, transport_derivative
from src.gps.policy_step import policy_rollout
from src.gps.rot import rot_rewards, state_features

from ..clone_start.fit import CheckedJacobian
from ..common import RAW, MeteredReacher, T, write_json
from ..confirm import SEEDS, read_actor
from ..eta_check import saved_first
from ..fit_followup.limits import feedback64, rk_stages, tight_loss
from ..fit_followup.slopes import adjoints, rollout64
from .collect import DATA


def verify_rk(env, x, u):
    angles = []
    for state, command in zip(x[0, :-1], u[0], strict=True):
        record = rk_stages(env, state, command)
        assert not any(record["active"])
        angles.extend(record["angles"])
    return float(3 - np.max(np.abs(angles)))


def main():
    DATA.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    env = MeteredReacher()
    rows, instrumented = [], 0
    for seed in SEEDS:
        parent = saved_first(seed)
        roots, scale = parent["states"][:, 0], float(parent["scale"])
        actor_file = RAW / "fit_followup" / f"clone{seed}" / "supervised.npz"
        actor = read_actor(actor_file)
        x, u = policy_rollout(env, actor, roots, T)
        before = parameters_to_vector(actor.parameters()).detach().clone()
        fit = EpisodePolicyStep(env, actor, scale, jacobian=CheckedJacobian())
        hist, new_x, new_u = fit.update(x, steps=1)
        displacement = parameters_to_vector(actor.parameters()).detach() - before

        def features(path):
            return state_features(env.tie_features(path[:, 1:]), scale)

        # Verify the contact-free parameter derivative even if the default line search overshoots.
        inside = np.max(abs(x[:, :, 2]), axis=1) < 2.5
        index = int(np.flatnonzero(inside)[0])
        model = read_actor(actor_file).double()
        root = roots[index : index + 1]
        base_x, base_u = rollout64(env, model, root)
        ref = features(base_x)
        worst_margin = verify_rk(env, base_x, base_u)
        instrumented += T
        a, b = native_jacobians(env, base_x[:, :-1], base_u, h=1e-7)
        # Confirm every native transition stencil stays on this smooth branch.
        for coord in range(6):
            for sign in (-1, 1):
                xs, us = base_x.copy(), base_u.copy()
                if coord < 4:
                    xs[0, :-1, DYNAMIC[coord]] += sign * 1e-7
                else:
                    us[0, :, coord - 4] += sign * 1e-7
                worst_margin = min(worst_margin, verify_rk(env, xs, us))
                instrumented += T
        _, grad = transport_derivative(ref, ref)
        g = grad[..., :4] * np.array([1, 1, env.dt, env.dt])
        co = adjoints(a + b @ feedback64(model, base_x[:, :-1]), g)
        tangent = 1 - base_u**2  # final pre-tanh bias
        predicted = np.einsum("btj,btji,bti->i", co, b, tangent)
        fd = []
        initial_bias = model.net[-1].bias.detach().clone()
        for width in (2.0**-18, 2.0**-20):
            axes = []
            for dim in range(2):
                costs = []
                for sign in (-1, 1):
                    with torch.no_grad():
                        model.net[-1].bias.copy_(initial_bias)
                        model.net[-1].bias[dim] += sign * width
                    px, pu = rollout64(env, model, root)
                    worst_margin = min(worst_margin, verify_rk(env, px, pu))
                    instrumented += T
                    costs.append(
                        [
                            float(-rot_rewards(features(px), ref).sum()),
                            tight_loss(features(px), ref).item(),
                        ]
                    )
                axes.append((np.diff(costs, axis=0)[0] / (2 * width)).tolist())
            fd.append(axes)
        with torch.no_grad():
            model.net[-1].bias.copy_(initial_bias)
        assert worst_margin > 0
        # Gradient of the raw loss in the two final-bias directions on the entire bank.
        batch_x, batch_u = rollout64(env, model, roots)
        batch_ref = features(batch_x)
        h = 2.0**-19
        bank_grad = []
        for dim in range(2):
            vals = []
            for sign in (-1, 1):
                with torch.no_grad():
                    model.net[-1].bias.copy_(initial_bias)
                    model.net[-1].bias[dim] += sign * h
                px, _ = rollout64(env, model, roots)
                vals.append(tight_loss(features(px), batch_ref).mean())
            bank_grad.append(float((vals[1] - vals[0]) / (2 * h)))
        dist_step = np.sqrt(np.square(new_u - u).mean())
        rows.append(
            dict(
                seed=seed,
                contact_free_index=index,
                min_internal_margin_rad=worst_margin,
                predicted=predicted.tolist(),
                fd=fd,
                full_bank_bias_fd=bank_grad,
                full_bank_step=hist[0].tolist(),
                maximum_parameter_change=displacement.abs().max().item(),
                action_rms_change=float(dist_step),
                full_bank_rot_after=float(
                    -rot_rewards(features(new_x), features(x)).sum(-1).mean()
                ),
            )
        )
    write_json(
        DATA / "self_projection.json",
        dict(
            rows=rows,
            controls=env.controls + instrumented,
            batched_controls=env.controls,
            rk_replay_controls=instrumented,
        ),
    )
    for row in rows:
        print(
            row["seed"],
            row["full_bank_step"],
            row["predicted"],
            row["fd"][-1],
            row["action_rms_change"],
        )


if __name__ == "__main__":
    main()
