"""Beta-weighted net exposure of a backtest book.

Informational only, never a gate. Earlier work found the book factor-exposure
measure NOT viable as a gate; this diagnostic is a different, simpler number,
but it is held to the same rule: it reports, nothing reads it to accept or
reject a strategy.

* ``dollar_net``: sum of signed position notional / gross notional.
* ``beta_net``: sum of ``notional_i * beta_i`` / gross notional, where
  ``beta_i`` is ``construction.trailing_betas`` (EWMA beta with Vasicek
  shrinkage against the equal-weight mean log return of the bar-universe
  names) over the ``lookback_bars`` primary-frequency returns ending at the
  bar that closes at ``t``. Only closes at or before ``t`` are read, so there
  is no look-ahead. This is the beta beta-neutral construction balances at the
  default equal-weight benchmark, so a book built with that default reads ~0
  here at the same lookback. A book whose ``beta_benchmark`` is not
  equal-weight is measured against a different series than this diagnostic.

``beta_net`` is NaN at a snapshot where it is undefined: fewer than
``lookback_bars + 1`` closes so far, a held name without a full finite window,
fewer than two names with a full window, or a zero-variance universe return
(the cases ``trailing_betas`` would reject).
"""

from __future__ import annotations

import io
import math
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Dict, Iterable, Mapping, Optional, TypedDict

import numpy as np
import pandas as pd

from rivus.core.backtesting.constant import BETA_NET_EXPOSURE_ARTIFACT, BETA_NET_LOOKBACK_BARS
from rivus.core.infra.storage.base import StorageBackend
from rivus.core.market_data.bars.bar_builder import Frequency, bar_end_instant
from rivus.core.strategies.pipeline.construction import trailing_betas
from rivus.core.trading.recording.types import PortfolioSnapshotRow

if TYPE_CHECKING:
    from rivus.core.trading.engine.result import EngineResult


@dataclass(frozen=True)
class BetaNetExposure:
    """Per-snapshot exposure series (index ``timestamp``, UTC)."""

    series: pd.DataFrame  # columns: beta_net, dollar_net, gross_notional
    lookback_bars: int


def universe_close_panel(
    bars: Mapping[str, Mapping[str, list]],
    warmup_seed_bars: Mapping[str, Mapping[str, list]],
    frequency: str,
    instrument_ids: Iterable[str],
) -> pd.DataFrame:
    """Wide close panel indexed by bar END instant (UTC, the snapshot clock).

    Fails loud on tz-naive bars: the snapshot clock is tz-aware, and a silent
    comparison mismatch would misplace every window.
    """
    # ponytail: Python loop over every bar (~1M bars/s); vectorize from bar
    # timestamps + FREQUENCY_DELTAS if panel build shows up in run time.
    columns: Dict[str, pd.Series] = {}
    for instrument_id in instrument_ids:
        seed = warmup_seed_bars.get(instrument_id, {}).get(frequency, [])
        rows = [*seed, *bars[instrument_id][frequency]]
        if any(b.timestamp.tzinfo is None for b in rows):
            raise ValueError(
                f"beta_net_exposure: {instrument_id} {frequency} bar timestamps are tz-naive; "
                "bar end instants must be tz-aware to compare with snapshot timestamps"
            )
        index = pd.DatetimeIndex([bar_end_instant(b, Frequency(frequency)) for b in rows])
        series = pd.Series([float(b.close) for b in rows], index=index, dtype=float)
        columns[instrument_id] = series[~series.index.duplicated(keep="last")]
    return pd.concat(columns, axis=1).sort_index()


def compute_beta_net_exposure(
    snapshots: Iterable[PortfolioSnapshotRow], closes: pd.DataFrame, lookback_bars: int
) -> Optional[BetaNetExposure]:
    """Series over every snapshot with gross notional > 0; None if there is none."""
    values = closes.to_numpy(dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        log_closes = np.where(values > 0, np.log(values), np.nan)
    names = list(closes.columns)
    rows = []
    for snap in snapshots:
        notional = {
            i: float(p.market_value) for i, p in snap.portfolio.positions.items() if not p.is_flat
        }
        gross = sum(abs(v) for v in notional.values())
        if gross == 0.0:
            continue
        end = int(closes.index.searchsorted(pd.Timestamp(snap.timestamp), side="right"))
        beta_net = _beta_net(notional, log_closes, names, end, lookback_bars)
        rows.append((snap.timestamp, beta_net, sum(notional.values()) / gross, gross))
    if not rows:
        return None
    frame = pd.DataFrame(rows, columns=["timestamp", "beta_net", "dollar_net", "gross_notional"])
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
    # The final snapshot (engine end time) can land before the last periodic
    # one; order by time so ``_last`` is the latest snapshot, one row per instant.
    series = frame.set_index("timestamp").sort_index(kind="stable")
    series = series[~series.index.duplicated(keep="last")]
    return BetaNetExposure(series=series, lookback_bars=lookback_bars)


def _beta_net(
    notional: Mapping[str, float],
    log_closes: np.ndarray,
    names: list[str],
    end: int,
    lookback_bars: int,
) -> float:
    if end < lookback_bars + 1:
        return math.nan
    rets = np.diff(log_closes[end - lookback_bars - 1 : end], axis=0)
    clean = {n: rets[:, k] for k, n in enumerate(names) if np.all(np.isfinite(rets[:, k]))}
    if len(clean) < 2 or not set(notional) <= set(clean):
        return math.nan
    if float(np.var(np.vstack(list(clean.values())).mean(axis=0), ddof=1)) <= 0.0:
        return math.nan
    betas = trailing_betas(clean)
    return sum(v * betas[i] for i, v in notional.items()) / sum(abs(v) for v in notional.values())


def attach_beta_net_exposure(
    result: EngineResult,
    bars: Mapping[str, Mapping[str, list]],
    warmup_seed_bars: Mapping[str, Mapping[str, list]],
    frequency: str,
    excluded_ids: Iterable[str],
) -> EngineResult:
    """``result`` carrying the run's diagnostic, or unchanged when it does not apply."""
    excluded = set(excluded_ids)
    universe = sorted(i for i, f in bars.items() if frequency in f and i not in excluded)
    if len(universe) < 2:
        return result
    closes = universe_close_panel(bars, warmup_seed_bars, frequency, universe)
    exposure = compute_beta_net_exposure(result.portfolio_snapshots, closes, BETA_NET_LOOKBACK_BARS)
    if exposure is None:
        return result
    return replace(result, beta_net_exposure=exposure)


class BetaNetExposureFields(TypedDict, total=False):
    """Net-exposure scalars of a result summary; the beta ones need a full beta window."""

    beta_net_lookback_bars: int
    beta_net_exposure_bars: int
    dollar_net_exposure_mean: float
    dollar_net_exposure_max_abs: float
    beta_net_exposure_mean: float
    beta_net_exposure_max_abs: float
    beta_net_exposure_last: float


def beta_net_exposure_summary_fields(exposure: Optional[BetaNetExposure]) -> BetaNetExposureFields:
    """Scalar summary keys; ``{}`` (exact prior shape) when there is no series."""
    if exposure is None:
        return {}
    dollar = exposure.series["dollar_net"]
    beta = exposure.series["beta_net"].dropna()
    fields: BetaNetExposureFields = {
        "beta_net_lookback_bars": exposure.lookback_bars,
        "beta_net_exposure_bars": int(beta.size),
        "dollar_net_exposure_mean": float(dollar.mean()),
        "dollar_net_exposure_max_abs": float(dollar.abs().max()),
    }
    if beta.size:
        fields["beta_net_exposure_mean"] = float(beta.mean())
        fields["beta_net_exposure_max_abs"] = float(beta.abs().max())
        fields["beta_net_exposure_last"] = float(beta.iloc[-1])
    return fields


def format_beta_net_exposure_line(fields: BetaNetExposureFields) -> str:
    """One summary-text line for the fields above (informational, not a gate)."""
    dollar = (
        f"dollar net mean {fields['dollar_net_exposure_mean']:+.4f} "
        f"max|.| {fields['dollar_net_exposure_max_abs']:.4f}"
    )
    if fields["beta_net_exposure_bars"] == 0:
        beta = f"beta net n/a (no full {fields['beta_net_lookback_bars']}-bar window)"
    else:
        beta = (
            f"beta net mean {fields['beta_net_exposure_mean']:+.4f} "
            f"max|.| {fields['beta_net_exposure_max_abs']:.4f} "
            f"last {fields['beta_net_exposure_last']:+.4f} "
            f"({fields['beta_net_exposure_bars']} snapshots, "
            f"{fields['beta_net_lookback_bars']}-bar beta)"
        )
    return f"  Net exposure / gross (informational, not a gate): {beta}; {dollar}"


def write_beta_net_exposure_artifact(
    backend: StorageBackend, base_key: str, exposure: BetaNetExposure
) -> str:
    """Write the per-snapshot series as Parquet under the result prefix."""
    key = f"{base_key}/{BETA_NET_EXPOSURE_ARTIFACT}"
    buffer = io.BytesIO()
    exposure.series.to_parquet(buffer)
    backend.write_bytes(key, buffer.getvalue())
    return key
