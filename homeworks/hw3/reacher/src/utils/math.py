"""Weights for MPPI."""

import numpy as np


def effective_sample_size(weights: np.ndarray) -> float:
    """N_eff = 1 / sum(w_k^2). Between 1 (one sample has all the weight) and K (uniform)."""
    return float(1.0 / np.sum(weights**2))


def softmin_weights(S: np.ndarray, lam: float) -> np.ndarray:
    """w_k = exp(-(S_k - min S) / lam) / eta, the weights of Williams et al. 2017 (Algorithm 2)."""
    w = np.exp(-(S - np.min(S)) / lam)
    return w / np.sum(w)


def temperature_for_ess(S: np.ndarray, n_eff: float, iterations: int = 60) -> float:
    """The temperature lam at which softmin_weights(S, lam) has effective sample size n_eff.

    N_eff grows with lam, so this bisects on log(lam). Used when the temperature is not
    fixed: a cost scale that changes (for example when a tie is added) then needs no retuning.
    """
    spread = float(np.max(S) - np.min(S))
    if spread == 0.0:
        return 1.0
    lo, hi = np.log(spread * 1e-8), np.log(spread * 1e8)
    for _ in range(iterations):
        mid = 0.5 * (lo + hi)
        if effective_sample_size(softmin_weights(S, np.exp(mid))) < n_eff:
            lo = mid
        else:
            hi = mid
    return float(np.exp(0.5 * (lo + hi)))
