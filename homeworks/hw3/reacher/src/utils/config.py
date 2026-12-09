"""Settings, one dataclass per piece. Each environment's values are in configs/<env>.json."""

import json
from dataclasses import dataclass, field
from pathlib import Path

CONFIGS_DIR = Path(__file__).resolve().parents[2] / "configs"


@dataclass
class MPPIConfig:
    """Receding-horizon MPPI (MPPI.plan_step)."""

    K: int = 512  # noisy copies of the plan per pass
    H: int = 32  # planning horizon, in controls
    noise_sigma: float = 0.36  # std of the action noise
    lam: float | None = None  # fixed temperature; used when ess_fraction is None
    ess_fraction: float | None = 1 / 64  # else: temperature set so this share of K has weight
    first_passes: int = 8  # passes at the first control of an episode (one pass after that)


@dataclass
class TrajOptConfig:
    """Whole-sequence path-integral optimization from a fixed start."""

    K: int = 512
    noise_sigma: float = 0.36  # starting noise; halved each time progress stalls
    noise_min: float = 0.36 / 16  # finished when the noise would fall below this
    ess_fraction: float = 1 / 64
    eps: float = 1e-3  # "progress" = best cost improved by this relative amount
    patience: int = 5  # passes without progress before the noise is halved
    max_passes: int = 400


@dataclass
class PolicyConfig:
    hidden_dims: tuple[int, ...] = (256, 256)
    lr: float = 3e-4
    final_scale: float = 0.01  # the last layer starts small, so an untrained policy acts near zero


@dataclass
class GPSConfig:
    episode_len: int = 50  # T, controls in an episode
    n_starts: int = 64  # training start states (reset seeds train_seed0 + i)
    n_eval: int = 64  # held-out start states (reset seeds eval_seed0 + i)
    train_seed0: int = 100_000
    eval_seed0: int = 200_000
    rounds: int = 8
    eta: float = 0.0  # weight of the tie in the trajectory's cost, from round 2 on
    resolve_each_round: bool = False  # also refresh the task-only teacher at eta=0
    tie: str = "state"  # state | action: which tie the trajectory step uses when eta > 0
    policy_step: str = "rot"  # state-only ROT, or the explicit clone baseline
    state_geometry: str = "cosine"  # cosine or lifted (magnitude-sensitive)
    episode_updates: int = 64  # direct full-batch episode-gradient steps per fit
    updates: int = 5000  # gradient updates per policy step
    batch_size: int = 256
    # ROT policy step
    episodes_per_start: int = 4  # noisy policy episodes collected per start per round
    explore_noise: float = 0.2
    tau: float = 0.005  # target-network averaging rate
    target_noise: float = 0.2
    target_clip: float = 0.5
    policy_delay: int = 2  # critic updates per policy update


@dataclass
class EnvConfig:
    mppi: MPPIConfig = field(default_factory=MPPIConfig)
    trajopt: TrajOptConfig = field(default_factory=TrajOptConfig)
    policy: PolicyConfig = field(default_factory=PolicyConfig)
    gps: GPSConfig = field(default_factory=GPSConfig)


def load(env_name: str) -> EnvConfig:
    """configs/<env_name>.json -> EnvConfig. Keys that are absent keep the defaults above."""
    raw = json.loads((CONFIGS_DIR / f"{env_name}.json").read_text())
    policy = dict(raw.get("policy", {}))
    if "hidden_dims" in policy:
        policy["hidden_dims"] = tuple(policy["hidden_dims"])
    return EnvConfig(
        mppi=MPPIConfig(**raw.get("mppi", {})),
        trajopt=TrajOptConfig(**raw.get("trajopt", {})),
        policy=PolicyConfig(**policy),
        gps=GPSConfig(**raw.get("gps", {})),
    )
