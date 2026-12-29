"""Ledoit-Wolf covariance shrinkage estimator (constant-correlation target).

This module is conceptually inspired by the shrinkage estimators described in
Microsoft's qlib (``qlib/model/riskmodel/shrink.py``, MIT-licensed,
https://github.com/microsoft/qlib) — no qlib source code is vendored or copied
(qlib is not a dependency of this repo). The formula below is implemented
directly from the published Ledoit & Wolf paper, not from qlib's source.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import numpy as np
import numpy.typing as npt


class ShrinkageTarget(StrEnum):
    """Structured shrinkage target used to regularize the sample covariance."""

    CONSTANT_CORRELATION = "constant_correlation"


@dataclass(frozen=True)
class ShrunkCovariance:
    """Result of a Ledoit-Wolf shrinkage estimation.

    ``matrix`` is ``(n, n)`` symmetric PSD; ``intensity`` in [0, 1] (0 keeps the sample covariance,
    1 returns the target).
    """

    matrix: npt.NDArray[np.float64]
    intensity: float
    target: ShrinkageTarget


class LedoitWolfShrinkage:
    """Estimate a shrunk covariance matrix from a real return series."""

    def __init__(self, target: ShrinkageTarget = ShrinkageTarget.CONSTANT_CORRELATION) -> None:
        if target is not ShrinkageTarget.CONSTANT_CORRELATION:
            raise ValueError(
                f"Unsupported shrinkage target {target!r}; "
                f"only {ShrinkageTarget.CONSTANT_CORRELATION!r} is implemented."
            )
        self._target = target

    def estimate(self, returns: npt.NDArray[np.float64]) -> ShrunkCovariance:
        """Compute the shrunk covariance from a ``(T, N)`` return matrix.

        ``returns`` is ``(T, N)`` with at least two observations and no non-finite value.
        """
        if returns.ndim != 2:
            raise ValueError(f"returns must be 2-D (T, N), got shape {returns.shape}")

        t, n = returns.shape
        if t < 2:
            raise ValueError(f"returns must have at least 2 observations, got T={t}")
        if n < 1:
            raise ValueError(f"returns must have at least 1 instrument, got N={n}")
        if not np.all(np.isfinite(returns)):
            raise ValueError("returns contains non-finite values (NaN/inf)")

        x = np.asarray(returns, dtype=np.float64)
        x = x - x.mean(axis=0, keepdims=True)

        # Sample covariance with the 1/T (population) normalization used by
        # Ledoit & Wolf throughout the paper's derivation.
        sample = (x.T @ x) / t

        var = np.diag(sample).copy()
        sqrt_var = np.sqrt(var)

        # Constant-correlation prior F.
        outer_std = np.outer(sqrt_var, sqrt_var)
        if n > 1:
            corr = sample / outer_std
            r_bar = (corr.sum() - n) / (n * (n - 1))
        else:
            r_bar = 0.0
        prior = r_bar * outer_std
        np.fill_diagonal(prior, var)

        # pi-hat: sum of asymptotic variances of the sample covariance entries.
        y = x**2
        phi_mat = (y.T @ y) / t - sample**2
        phi = float(phi_mat.sum())

        # rho-hat: pi-diagonal plus the covariance between the sample and the
        # prior's estimation error, per the constant-correlation derivation.
        term1 = ((x**3).T @ x) / t
        # The three subtracted/added terms in the textbook derivation
        # (var_i*sample_ij, sample_ij*var_i, var_i*sample_ij again) are
        # numerically identical under this broadcast, so they collapse to a
        # single term rather than three distinct ones.
        theta_mat = term1 - var[:, None] * sample
        np.fill_diagonal(theta_mat, 0.0)

        if n > 1:
            ratio = np.outer(1.0 / sqrt_var, sqrt_var)
            rho = float(np.diag(phi_mat).sum() + r_bar * (ratio * theta_mat).sum())
        else:
            rho = float(np.diag(phi_mat).sum())

        # gamma-hat: squared Frobenius distance between sample and prior.
        gamma = float(np.sum((sample - prior) ** 2))

        # Optimal shrinkage intensity. gamma == 0 means the sample already
        # equals the constant-correlation target (e.g. N == 1, or N == 2 where
        # the single correlation is by definition the average); shrinkage is
        # then irrelevant and the two matrices are identical.
        if gamma <= 0.0:
            intensity = 0.0
        else:
            kappa = (phi - rho) / gamma
            intensity = float(max(0.0, min(1.0, kappa / t)))

        shrunk = intensity * prior + (1.0 - intensity) * sample
        # Enforce exact symmetry against floating-point drift.
        shrunk = 0.5 * (shrunk + shrunk.T)

        return ShrunkCovariance(matrix=shrunk, intensity=intensity, target=self._target)
