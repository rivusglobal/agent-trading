"""WorldQuant-style portfolio metrics for alpha score panels."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
import pandas as pd

from rivus.core.infra.numeric_coerce import to_float, to_int
from rivus.core.research.features.bar.grid import BarGrid

_FREQ_PERIODS_PER_YEAR: dict[str, float] = {
    "1h": 24.0 * 365.0,
    "4h": 6.0 * 365.0,
    "1d": 252.0,
}


@dataclass(frozen=True)
class WorldQuantSettings:
    """Settings for the deterministic BRAIN-like score-to-portfolio transform."""

    delay: int = 1
    decay: int = 1
    neutralization: str = "market"
    truncation: float | None = 0.08
    nan_handling: str = "zero"
    periods_per_year: float | None = None

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, object] | None,
        *,
        require_explicit: bool = False,
    ) -> "WorldQuantSettings":
        raw = dict(config or {})
        if require_explicit:
            required = {"delay", "decay", "neutralization", "truncation", "nan_handling"}
            missing = sorted(required - raw.keys())
            if missing:
                raise ValueError(
                    "worldquant portfolio_metrics requires explicit settings: " + ", ".join(missing)
                )
        return cls(
            delay=to_int(raw.get("delay", 1)),
            decay=to_int(raw.get("decay", 1)),
            neutralization=str(raw.get("neutralization", "market")).strip().lower(),
            truncation=(to_float(raw["truncation"]) if raw.get("truncation") is not None else None),
            nan_handling=str(raw.get("nan_handling", "zero")).strip().lower(),
            periods_per_year=(
                to_float(raw["periods_per_year"])
                if raw.get("periods_per_year") is not None
                else None
            ),
        )


def compute_worldquant_metrics(
    signal_df: pd.DataFrame,
    close_df: pd.DataFrame,
    *,
    bar_frequency: str,
    settings: WorldQuantSettings | None = None,
    bar_grid: BarGrid | None = None,
) -> dict[str, object]:
    """Compute BRAIN-like portfolio metrics from scores and close prices.

    With an index membership on ``bar_grid``, a non-member has no score and no weight.
    """
    cfg = settings or WorldQuantSettings()
    _validate_settings(cfg)

    common_index = signal_df.index.intersection(close_df.index)
    common_columns = signal_df.columns.intersection(close_df.columns)
    if len(common_index) == 0 or len(common_columns) == 0:
        raise ValueError("worldquant metrics require overlapping signal and close panels")

    scores = signal_df.loc[common_index, common_columns].sort_index().astype(float)
    closes = close_df.loc[common_index, common_columns].sort_index().astype(float)
    members = (
        pd.DataFrame(True, index=scores.index, columns=scores.columns)
        if bar_grid is None
        else bar_grid.member_cells(scores.index, scores.columns)
    )
    scores = _clean_scores(scores, cfg.nan_handling, members)
    scores = _neutralize(scores, cfg.neutralization)
    if cfg.decay > 1:
        # Decay must not carry a leaver's old score past its exit.
        scores = scores.rolling(cfg.decay, min_periods=1).mean()
        scores = _neutralize(scores.where(members), cfg.neutralization)

    target_weights = _scores_to_weights(scores)
    if cfg.truncation is not None:
        target_weights = _truncate_weights(target_weights, cfg.truncation)

    delayed_weights = target_weights.shift(cfg.delay).fillna(0.0)
    asset_returns = closes.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)
    weighted_returns = delayed_weights * asset_returns
    missing_weighted_leg = delayed_weights.ne(0.0) & asset_returns.isna()
    valid_return_rows = ~missing_weighted_leg.any(axis=1)
    portfolio_returns = weighted_returns.sum(axis=1, min_count=1)
    portfolio_returns = portfolio_returns.loc[valid_return_rows].dropna()
    turnovers = (delayed_weights - delayed_weights.shift(1).fillna(0.0)).abs().sum(axis=1)
    turnovers = turnovers.loc[portfolio_returns.index]
    gross_exposure = delayed_weights.abs().sum(axis=1).loc[portfolio_returns.index]
    active_periods = int((gross_exposure > 0.0).sum())

    if portfolio_returns.empty or active_periods == 0:
        raise ValueError("worldquant metrics require at least one active return period")

    periods_per_year = cfg.periods_per_year or _periods_per_year(bar_frequency)
    mean_return = float(portfolio_returns.mean())
    std_return = float(portfolio_returns.std(ddof=1)) if len(portfolio_returns) > 1 else 0.0
    sharpe = mean_return / std_return * float(np.sqrt(periods_per_year)) if std_return > 0 else 0.0
    annualized_return = mean_return * periods_per_year
    cumulative = (1.0 + portfolio_returns).cumprod()
    total_return = float(cumulative.iloc[-1] - 1.0)
    drawdown = cumulative / cumulative.cummax() - 1.0
    max_drawdown = float(drawdown.min())
    turnover = float(turnovers.mean())
    fitness = _fitness(sharpe, annualized_return, turnover)

    return {
        "mode": "worldquant",
        "delay": cfg.delay,
        "decay": cfg.decay,
        "neutralization": cfg.neutralization,
        "truncation": cfg.truncation,
        "nan_handling": cfg.nan_handling,
        "periods_per_year": periods_per_year,
        "n_periods": int(len(portfolio_returns)),
        "active_periods": active_periods,
        "mean_period_return": mean_return,
        "annualized_return": float(annualized_return),
        "total_return": total_return,
        "sharpe": float(sharpe),
        "turnover": turnover,
        "fitness": float(fitness),
        "max_drawdown": max_drawdown,
        "win_rate": float((portfolio_returns > 0.0).mean()),
        "mean_gross_exposure": float(gross_exposure.mean()),
    }


def _validate_settings(settings: WorldQuantSettings) -> None:
    if settings.delay < 0:
        raise ValueError("worldquant delay must be non-negative")
    if settings.decay < 1:
        raise ValueError("worldquant decay must be >= 1")
    if settings.neutralization not in {"none", "market"}:
        raise ValueError("worldquant neutralization must be one of: none, market")
    if settings.nan_handling not in {"zero", "drop"}:
        raise ValueError("worldquant nan_handling must be one of: zero, drop")
    if settings.truncation is not None and not 0.0 < settings.truncation <= 1.0:
        raise ValueError("worldquant truncation must be in (0, 1]")
    if settings.periods_per_year is not None and settings.periods_per_year <= 0.0:
        raise ValueError("worldquant periods_per_year must be positive")


def _clean_scores(scores: pd.DataFrame, nan_handling: str, members: pd.DataFrame) -> pd.DataFrame:
    cleaned = scores.replace([np.inf, -np.inf], np.nan).where(members)
    if nan_handling == "zero":
        return cleaned.fillna(0.0).where(members)
    return cleaned.loc[~(cleaned.isna() & members.loc[cleaned.index]).any(axis=1)]


def _neutralize(scores: pd.DataFrame, neutralization: str) -> pd.DataFrame:
    if neutralization == "none":
        return scores
    return scores.sub(scores.mean(axis=1), axis=0)


def _scores_to_weights(scores: pd.DataFrame) -> pd.DataFrame:
    gross = scores.abs().sum(axis=1)
    weights = scores.div(gross.replace(0.0, np.nan), axis=0)
    return weights.fillna(0.0)


def _truncate_weights(weights: pd.DataFrame, truncation: float) -> pd.DataFrame:
    return weights.clip(lower=-truncation, upper=truncation).fillna(0.0)


def _periods_per_year(bar_frequency: str) -> float:
    if bar_frequency in _FREQ_PERIODS_PER_YEAR:
        return _FREQ_PERIODS_PER_YEAR[bar_frequency]
    raise ValueError(
        f"worldquant metrics do not know annualization for bar_frequency={bar_frequency!r}"
    )


def _fitness(sharpe: float, annualized_return: float, turnover: float) -> float:
    return sharpe * float(np.sqrt(abs(annualized_return) / max(turnover, 0.125)))
