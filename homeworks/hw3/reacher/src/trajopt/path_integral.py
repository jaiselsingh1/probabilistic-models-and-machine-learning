"""Path-integral trajectory optimization from a fixed reset.

Every pass simulates complete candidate sequences and updates the nominal sequence by
its softmin-weighted perturbation. Only the final retained sequence is handed to GPS.
"""

from collections.abc import Callable

import numpy as np

from src.envs.base import BaseEnv
from src.utils.config import TrajOptConfig
from src.utils.math import effective_sample_size, softmin_weights, temperature_for_ess

# Batch of complete post-control state paths and proposed controls -> extra cost per path.
PriorCost = Callable[[np.ndarray, np.ndarray], np.ndarray]


class PathIntegralOptimizer:
    def __init__(self, env: BaseEnv, seed: int | None = None):
        self.env = env
        self.nu = env.action_dim
        self.low, self.high = env.action_bounds
        self.rng = np.random.default_rng(seed)

    def _weights(
        self, S: np.ndarray, lam: float | None, ess_fraction: float | None
    ) -> tuple[np.ndarray, float]:
        if ess_fraction is not None:
            lam = temperature_for_ess(S, ess_fraction * len(S))
        return softmin_weights(S, lam), lam

    def _pass(
        self,
        state: np.ndarray,
        U: np.ndarray,
        K: int,
        sigma: float,
        prior_cost: PriorCost | None,
        lam: float | None,
        ess_fraction: float | None,
    ) -> tuple[np.ndarray, dict]:
        """One sampling pass on the plan U from `state`. Copy 0 is U itself, without noise."""
        noise = sigma * self.rng.standard_normal((K, *U.shape))
        noise[0] = 0.0
        U_k = np.clip(U[None] + noise, self.low, self.high)
        states, costs = self.env.batch_rollout(state, U_k)
        S = costs + (prior_cost(states, U_k) if prior_cost is not None else 0.0)
        w, lam = self._weights(S, lam, ess_fraction)
        U_new = np.clip(U + np.einsum("k,kha->ha", w, U_k - U[None]), self.low, self.high)
        info = {
            "score_plan": float(S[0]),  # the score of U itself (before this pass's update)
            "cost_plan": float(costs[0]),
            "cost_min": float(costs.min()),
            "cost_mean": float(costs.mean()),
            "n_eff": effective_sample_size(w),
            "lam": float(lam),
        }
        return U_new, info

    def optimize(
        self,
        state: np.ndarray,
        T: int,
        cfg: TrajOptConfig | None = None,
        prior_cost: PriorCost | None = None,
        U0: np.ndarray | None = None,
    ) -> tuple[np.ndarray, dict]:
        """Return the best complete T-control sequence evaluated from the fixed reset.

        Stop rule: when the best score has not improved by cfg.eps (relative) in cfg.patience
        passes, go back to the best sequence and halve the noise; finished when the noise
        would fall below cfg.noise_min. Returns (U (T, nu), info).
        """
        c = cfg or TrajOptConfig()
        search = SequenceSearch(self, state, T, c, prior_cost, U0)
        for _ in range(c.max_passes):
            search.advance()
            if search.converged:
                break
        return search.best_U, {
            "score": search.best_score,
            "passes": search.passes,
            "converged": search.converged,
        }


class SequenceSearch:
    """Resumable full-path solve. Paired searches can share an actual pass budget."""

    def __init__(self, solver, state, horizon, cfg, prior=None, initial=None):
        self.solver, self.state, self.cfg, self.prior = solver, state, cfg, prior
        self.U = (
            np.zeros((horizon, solver.nu))
            if initial is None
            else np.clip(initial, solver.low, solver.high).copy()
        )
        self.best_U = self.U.copy()
        self.best_score = self.mark = np.inf
        self.passes = self.since = 0
        self.sigma = cfg.noise_sigma
        self.converged = False

    def advance(self):
        c = self.cfg
        updated, info = self.solver._pass(
            self.state, self.U, c.K, self.sigma, self.prior, None, c.ess_fraction
        )
        self.passes += 1
        if info["score_plan"] < self.best_score:
            self.best_U, self.best_score = self.U.copy(), info["score_plan"]
        if not np.isfinite(self.mark) or self.best_score < self.mark - c.eps * abs(self.mark):
            self.mark, self.since, self.converged = self.best_score, 0, False
        else:
            self.since += 1
        self.U = updated
        if self.since >= c.patience and not self.converged:
            self.U, self.since = self.best_U.copy(), 0
            if self.sigma / 2 < c.noise_min:
                self.converged = True
            else:
                self.sigma /= 2
        return info
