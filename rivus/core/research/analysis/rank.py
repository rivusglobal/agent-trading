"""Tie-averaged ranks and Spearman correlation in numpy (no scipy import)."""

from __future__ import annotations

import numpy as np


def average_ranks(values: np.ndarray) -> np.ndarray:
    """1-based ranks of ``values`` with ties given their average rank (``scipy.stats.rankdata``)."""
    count = len(values)
    order = np.argsort(values, kind="stable")
    sorted_values = values[order]
    changes = sorted_values[1:] != sorted_values[:-1]
    del sorted_values
    ranks = np.empty(count)
    if changes.all():
        ranks[order] = np.arange(1.0, count + 1)
        return ranks
    boundaries = np.flatnonzero(changes) + 1
    starts = np.concatenate(([0], boundaries))
    ends = np.concatenate((boundaries, [count]))
    ranks[order] = np.repeat((starts + ends + 1) / 2.0, ends - starts)
    return ranks


def spearman_correlation(x: np.ndarray, y: np.ndarray) -> float:
    """Pearson correlation of the tie-averaged ranks (``scipy.stats.spearmanr(x, y).statistic``).

    NaN when either input is constant, where the correlation is undefined.
    """
    x_ranks = average_ranks(x)
    y_ranks = average_ranks(y)
    x_centered = x_ranks - x_ranks.mean()
    y_centered = y_ranks - y_ranks.mean()
    denominator = float(np.sqrt((x_centered**2).sum() * (y_centered**2).sum()))
    if denominator == 0.0:
        return float("nan")
    return float((x_centered * y_centered).sum()) / denominator
