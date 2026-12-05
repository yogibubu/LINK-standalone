"""Common roughness regularization for periodic potential fits."""

import numpy as np
from scipy.linalg import null_space

FOURIER_ROUGHNESS_ORDER = 5
FOURIER_REGULARIZATION = 1e-8


def fourier_roughness_weights(wavevectors):
    """Square-root Sobolev weights, equal for sine and cosine of a wave.

    The constant has zero penalty. The squared weight of a unit harmonic
    is one, with higher modes penalized by the fifth power of the squared
    wavevector norm shifted by one.
    """
    waves = np.asarray(wavevectors, dtype=float)
    k2 = np.sum(waves * waves, axis=-1)
    return np.where(k2 > 0, ((1 + k2) / 2) ** (FOURIER_ROUGHNESS_ORDER / 2), 0.0)


def solve_fourier_least_squares(design, values, penalty, *, constraints=None,
                                constraint_values=None,
                                regularization=FOURIER_REGULARIZATION):
    """Fit observations and preserve linear equality constraints separately.

    Interpolable data are retained to roundoff, selecting the interpolant
    by its spectral norm. Inconsistent observations use the regularized
    residual objective in the null space of the exact constraints.
    """
    a = np.asarray(design, dtype=float)
    y = np.asarray(values, dtype=float)
    p = np.asarray(penalty, dtype=float)
    if p.ndim == 1:
        p = np.diag(p)
    c = np.empty((0, a.shape[1])) if constraints is None else np.asarray(constraints, dtype=float)
    d = np.empty(0) if constraint_values is None else np.asarray(constraint_values, dtype=float)
    rows = np.vstack((c, a))
    targets = np.r_[d, y]
    # Precondition the interpolation solve by the coefficient roughness norm.
    # A null constant has a finite preconditioning scale and stays unpenalized
    # in the regression objective.
    weights = np.linalg.norm(p, axis=0)
    scale = 1.0 / np.where(weights > 0, weights, 1)
    scaled_rows = rows * scale
    candidate = scale * np.linalg.lstsq(scaled_rows, targets, rcond=1e-12)[0]
    residual = targets - rows @ candidate
    if np.max(np.abs(residual), initial=0.0) <= 1e-12 * max(
        1.0, np.max(np.abs(targets), initial=0.0)
    ):
        # Remove roundoff left by column scaling on exactly representable data.
        return candidate + scale * np.linalg.lstsq(scaled_rows, residual, rcond=1e-12)[0]
    initial = np.linalg.lstsq(c, d, rcond=1e-12)[0]
    if np.max(np.abs(c @ initial - d), initial=0.0) > 1e-10 * max(1.0, np.max(np.abs(d), initial=0.0)):
        raise ValueError("Fourier equality constraints are inconsistent")
    free = null_space(c, rcond=1e-12)
    strength = np.sqrt(max(float(regularization), FOURIER_REGULARIZATION))
    augmented = np.vstack((a, strength * p))
    rhs = np.r_[y, np.zeros(len(p))] - augmented @ initial
    return initial + free @ np.linalg.lstsq(augmented @ free, rhs, rcond=1e-12)[0]
