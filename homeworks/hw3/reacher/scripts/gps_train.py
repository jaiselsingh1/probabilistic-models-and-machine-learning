"""Fit a policy to trajectories solved from fixed resets with path-integral optimization.

  uv run gps_train reacher                         # keep the converged teacher paths
  uv run gps_train reacher --policy-step episode-rot --eta 1   # direct native episode update
  uv run gps_train reacher --policy-step clone     # explicit action-copying baseline

Each solve refines a complete control sequence from one reset. The policy then runs
closed loop from the same reset and learns from ROT rewards on its own state path.
The original task return is measured with the policy acting alone.
"""

import json
import sys
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
import torch
import tyro

from scripts.cli import CLI_MARKERS, EnvironmentArg, usage_error
from src.envs import make
from src.gps.coupling import action_tie, state_tie
from src.gps.episode_step import EpisodePolicyStep
from src.gps.policy_step import ROTPolicyStep, clone, policy_rollout
from src.gps.rot import ENTROPY, MARGINAL_RTOL, rot_rewards, state_features
from src.policy.deterministic_policy import DeterministicPolicy
from src.trajopt.path_integral import PathIntegralOptimizer
from src.utils.config import GPSConfig, load

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class GPSOverrides:
    """Options supplied on the command line override the environment's settings."""

    # Fit with TD3 (rot), the native episode gradient (episode-rot), or action copying (clone).
    policy_step: Literal["rot", "episode-rot", "clone", "reward"] | None = None
    # Ground cost for state transport. The direct episode update defaults to lifted cosine.
    state_geometry: Literal["cosine", "lifted"] | None = None
    # Weight on the distance to the incoming student in the teacher's objective from round two.
    eta: float | None = None
    # Re-solve task-only teachers each round even at eta=0.
    resolve_each_round: bool = False
    # Distance used in the teacher cost. ROT requires state distance.
    tie: Literal["state", "action"] | None = None
    # Number of outer teacher-and-student updates.
    rounds: int | None = None
    # Number of training resets per round.
    n_starts: Annotated[int | None, tyro.conf.arg(name="starts")] = None
    # Number of standalone scoring resets.
    n_eval: Annotated[int | None, tyro.conf.arg(name="eval-starts")] = None
    # First standalone scoring reset seed.
    eval_seed0: int | None = None
    # Optimizer steps per fit. The direct episode update counts full-batch proposals.
    updates: int | None = None

    def apply(self, defaults: GPSConfig) -> GPSConfig:
        values = {key: val for key, val in asdict(self).items() if val is not None}
        values["resolve_each_round"] = self.resolve_each_round or defaults.resolve_each_round
        if self.policy_step == "reward":
            print(
                "--policy-step reward now selects rot. Older reward runs used time alignment.",
                file=sys.stderr,
            )
            values["policy_step"] = "rot"
        if values.get("policy_step", defaults.policy_step) == "episode-rot":
            values.setdefault("updates", defaults.episode_updates)
            values.setdefault("state_geometry", "lifted")
        return replace(defaults, **values)


@dataclass(frozen=True)
class TrainOptions:
    env: EnvironmentArg = "reacher"
    gps: Annotated[GPSOverrides, tyro.conf.arg(name="")] = field(default_factory=GPSOverrides)
    # Seed for planner noise, policy initialization and training randomness.
    seed: int = 1
    # Output directory. Defaults to runs/gps/<env>_<step>_eta<eta>_seed<seed>.
    out: Path | None = None


def start_states(env, seed0: int, n: int) -> np.ndarray:
    """n start states: the environment's reset with seeds seed0, seed0 + 1, ..."""
    states = []
    for i in range(n):
        env.reset(seed=seed0 + i)
        states.append(env.get_state())
    return np.array(states)


def rollout(env, starts: np.ndarray, U: np.ndarray) -> np.ndarray:
    """States (N, T + 1, nstate) of the action sequences U (N, T, nu), one per start."""
    states, _ = env.batch_rollout(starts, U)
    return np.concatenate([starts[:, None], states], axis=1)


def episode_return(env, states: np.ndarray, actions: np.ndarray) -> np.ndarray:
    """Minus the task cost of each path. states (N, T + 1, nstate), actions (N, T, nu) -> (N,)."""
    return -env.rollout_cost(states[:, 1:], actions)


def main(argv: list[str] | None = None) -> int:
    o = tyro.cli(TrainOptions, prog="gps_train", args=argv, description=__doc__, config=CLI_MARKERS)

    env = make(o.env)
    try:  # the state tie is measured every round, whichever tie is in use
        env.tie_features(env.get_state())
    except NotImplementedError as error:
        usage_error("gps_train", f"{error} Define tie_features in src/envs/{o.env}.py.")

    cfg = load(o.env)
    g = cfg.gps = o.gps.apply(cfg.gps)
    if g.policy_step in ("rot", "episode-rot") and g.tie != "state":
        usage_error(
            "gps_train", "ROT compares only states. The action tie belongs to the clone baseline."
        )
    if not np.isfinite(g.eta) or g.eta < 0:
        usage_error("gps_train", "eta must be finite and nonnegative")
    if min(g.n_starts, g.n_eval, g.rounds, g.updates) < 1:
        usage_error("gps_train", "start counts, rounds and updates must be positive")
    if max(g.train_seed0, g.eval_seed0) < min(g.train_seed0 + g.n_starts, g.eval_seed0 + g.n_eval):
        usage_error("gps_train", "training and evaluation reset ranges must be disjoint")
    name = f"{o.env}_{g.policy_step}_eta{g.eta:g}_seed{o.seed}"
    out = o.out or ROOT / "runs" / "gps" / name
    if (out / "log.jsonl").exists():
        raise SystemExit(f"{out} already holds a run; pass --out or remove it")
    out.mkdir(parents=True, exist_ok=True)
    spec = dict(
        ground_cost="cosine",
        entropy=ENTROPY,
        marginal_rtol=MARGINAL_RTOL,
        samples="uniform post-control states",
        policy_discount=1.0,
    )
    (out / "config.json").write_text(
        json.dumps(dict(env=o.env, seed=o.seed, rot=spec, **asdict(cfg)), indent=2)
    )

    T = g.episode_len
    train = start_states(env, g.train_seed0, g.n_starts)
    held_out = start_states(env, g.eval_seed0, g.n_eval)
    rng = np.random.default_rng(o.seed)
    gen = torch.Generator().manual_seed(o.seed)
    torch.manual_seed(o.seed)
    solver = PathIntegralOptimizer(env, seed=o.seed)
    obs_dim = env.observation(train[0]).shape[-1]
    policy = DeterministicPolicy(obs_dim, env.action_dim, cfg.policy)
    U = np.zeros((g.n_starts, T, env.action_dim))  # the trajectories' actions, one per start
    learner = optimizer = policy_states = magnitude_scale = None
    t0 = time.time()

    for r in range(1, g.rounds + 1):
        seconds = {}

        # ---- 1. trajectory step
        tic = time.time()
        passes, scores = [], []  # empty when reusing a previously converged teacher
        if r == 1 or g.eta > 0 or g.resolve_each_round:
            for i, x0 in enumerate(train):
                prior = None
                if r > 1 and g.eta > 0 and g.tie == "state":
                    prior = state_tie(env, policy_states[i], g.eta, magnitude_scale)
                elif r > 1 and g.eta > 0 and g.tie == "action":
                    prior = action_tie(env, policy, x0, g.eta)
                U[i], info = solver.optimize(x0, T, cfg.trajopt, prior, U0=U[i])
                if not info["converged"]:
                    raise RuntimeError(
                        f"Teacher at reset {g.train_seed0 + i}, round {r} hit the "
                        f"{info['passes']}-pass cap. No student fit for this round."
                    )
                passes.append(info["passes"])
                scores.append(float(info["score"]))
            traj_states = rollout(env, train, U)
        seconds["trajectory"] = round(time.time() - tic, 1)

        if r == 1:
            policy.set_normalizer(env.observation(traj_states))
            if g.state_geometry == "lifted":
                magnitude_scale = float(
                    np.sqrt((env.tie_features(traj_states[:, 1:]) ** 2).sum(-1).mean())
                )
            if g.policy_step == "episode-rot":
                learner = EpisodePolicyStep(env, policy, magnitude_scale, cfg.policy.lr)
            elif g.policy_step == "rot":
                learner = ROTPolicyStep(env, policy, g, cfg.policy, magnitude_scale)
            else:
                optimizer = torch.optim.Adam(policy.parameters(), cfg.policy.lr)

        # ---- 2. policy step
        tic = time.time()
        if g.policy_step == "episode-rot":
            history, _, _ = learner.update(traj_states, g.updates)
            step_info = {
                "fit_rot_before": float(history[0, 0]),
                "fit_rot_after": float(history[-1, -2]),
            }
        elif g.policy_step == "rot":
            learner.collect(train, rng)
            step_info = learner.update(traj_states, gen)
        else:
            obs = env.observation(traj_states[:, :-1]).reshape(-1, obs_dim)
            step_info = clone(policy, optimizer, obs, U.reshape(-1, env.action_dim), g, gen)
        seconds["policy"] = round(time.time() - tic, 1)

        # ---- 3. measure: the policy alone
        policy_states, policy_actions = policy_rollout(env, policy, train, T)
        eval_states, eval_actions = policy_rollout(env, policy, held_out, T)
        match_rewards = rot_rewards(
            state_features(env.tie_features(policy_states[:, 1:]), magnitude_scale),
            state_features(env.tie_features(traj_states[:, 1:]), magnitude_scale),
        )
        episode_match = -match_rewards.sum(axis=-1)
        eval_returns = episode_return(env, eval_states, eval_actions)
        if g.policy_step == "clone":
            at_traj = policy.act(env.observation(traj_states[:, :-1]))
            step_info["action_tie"] = ((at_traj - U) ** 2).sum(axis=(1, 2)).mean()
        row = {
            "round": r,
            "return_policy_held_out": eval_returns.mean(),
            "return_policy_train": episode_return(env, policy_states, policy_actions).mean(),
            "return_trajectory_train": episode_return(env, traj_states, U).mean(),
            "state_rot_cost": episode_match.mean(),
            "magnitude_scale": magnitude_scale,
            "policy_action_change": np.sqrt((np.diff(policy_actions, axis=1) ** 2).mean()),
            "trajectory_passes": passes,
            "trajectory_scores": scores,
            "trajectory_passes_median": float(np.median(passes)) if passes else 0.0,
            **step_info,
            "seconds": seconds,
            "elapsed_s": round(time.time() - t0),
        }
        row = {
            k: round(float(v), 4) if isinstance(v, (float, np.floating)) else v
            for k, v in row.items()
        }
        with open(out / "log.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)
        torch.save(policy.state_dict(), out / f"policy_round{r}.pt")
        np.savez(
            out / f"round{r}.npz",
            trajectory_states=traj_states,
            trajectory_actions=U,
            policy_states=policy_states,
            policy_actions=policy_actions,
            state_rot_cost=episode_match,
            policy_rot_rewards=match_rewards,
            eval_states=eval_states,
            eval_actions=eval_actions,
            eval_returns=eval_returns,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
