"""State matching from Haldar et al., Eq. 1 and Appendix A.

Each complete path is a uniform empirical measure. Compute a balanced entropic
transport plan for all pairs of state features and return its negative row costs.
There is no time, dynamics model or action argument in this calculation.
"""

import numpy as np

# Cosine ground costs lie in [0, 2]. This is the smoothing used in this implementation.
ENTROPY = 0.1
MARGINAL_RTOL = 1e-4


def state_features(features: np.ndarray, magnitude_scale: float | None = None) -> np.ndarray:
    """Lift a state z to (z, scale) so its cosine direction identifies its magnitude."""
    if magnitude_scale is None:
        return features
    if not np.isfinite(magnitude_scale) or magnitude_scale <= 0:
        raise ValueError("magnitude scale must be positive and finite")
    return np.concatenate([features, np.full(features.shape[:-1] + (1,), magnitude_scale)], -1)


def _directions(features: np.ndarray) -> np.ndarray:
    x = np.asarray(features, dtype=np.float64)
    if x.ndim not in (2, 3) or min(x.shape) == 0 or not np.isfinite(x).all():
        raise ValueError("expected a nonempty finite (steps, features) or batched path")
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    # A zero state is a distinct direction orthogonal to all nonzero states.
    unit = np.divide(x, norm, out=np.zeros_like(x), where=norm != 0)
    return np.concatenate((unit, norm == 0), axis=-1)


def transport_plan(cost: np.ndarray) -> np.ndarray:
    """Sinkhorn scaling for a cosine cost matrix or batch. Uniform row and column masses."""
    n, m = cost.shape[-2:]
    # Potentials depending on only the row or column do not change the minimizer.
    shifted = cost - cost.min(axis=-1, keepdims=True)
    kernel = np.exp(-(shifted - shifted.min(axis=-2, keepdims=True)) / ENTROPY)
    v = np.ones(kernel.shape[:-2] + (m,))
    for i in range(10_000):
        u = (1 / n) / np.einsum("...ij,...j->...i", kernel, v)
        v = (1 / m) / np.einsum("...ij,...i->...j", kernel, u)
        if i % 8 == 0:
            # The v update already fixes columns. Check rows against their prescribed mass.
            rows = u * np.einsum("...ij,...j->...i", kernel, v)
            if np.max(np.abs(n * rows - 1)) <= MARGINAL_RTOL:
                return u[..., :, None] * kernel * v[..., None, :]
    raise RuntimeError("ROT did not reach the uniform-marginal tolerance")


def rot_rewards(student: np.ndarray, teacher: np.ndarray) -> np.ndarray:
    """Negative row costs, one per student state. Their sum is minus the episode match cost.

    Inputs hold state features after each control. Each can be (T, d) or (B, T, d).
    A single path can be shared across a batch. Each pair gets its own transport plan.
    """
    x, y = _directions(student), _directions(teacher)
    if x.shape[-1] != y.shape[-1]:
        raise ValueError("student and teacher must use the same state features")
    batch = np.broadcast_shapes(x.shape[:-2], y.shape[:-2])
    n, m = x.shape[-2], y.shape[-2]
    b = batch[0] if batch else 1
    x = np.broadcast_to(x, (b, *x.shape[-2:]))
    y = np.broadcast_to(y, (b, *y.shape[-2:]))
    rewards = np.empty((b, n))
    # Limit the working set when scoring hundreds of candidate paths in one pass.
    chunk = max(1, 131_072 // (n * m))
    for start in range(0, b, chunk):
        k = slice(start, start + chunk)
        cost = np.clip(1 - x[k] @ y[k].swapaxes(-1, -2), 0, 2)
        rewards[k] = -np.einsum("bij,bij->bi", transport_plan(cost), cost)
    return rewards.reshape((*batch, n))
