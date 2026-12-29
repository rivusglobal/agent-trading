"""Pure PIT candlestick parser, orientation verifier, and pre-start snapshot extractor."""

from __future__ import annotations

import math
import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone

from rivus.adapters.kalshi.market_data.constant import (
    KALSHI_HOME_ASK,
    KALSHI_HOME_BID,
    KALSHI_HOME_MID,
    KALSHI_HOME_OPEN_INTEREST,
    KALSHI_HOME_VOLUME,
    KALSHI_MIN_PAIR_OVERLAP_FOR_CHECK,
    KALSHI_PAIR_SUM_TOLERANCE,
    KALSHI_PREGAME_SNAPSHOT_MAX_LOOKBACK,
    KALSHI_PREGAME_SNAPSHOT_OFFSETS,
    KALSHI_SPORTS_ODDS_FIELD_NAMES,
)
from rivus.adapters.kalshi.market_data.errors import KalshiOrientationError
from rivus.adapters.kalshi.market_data.types import (
    KalshiCandlestick,
    KalshiSportsGameSeries,
    KalshiSportsSeriesContext,
)
from rivus.core.market_data.fields.field.types import FieldObservation


@dataclass(frozen=True)
class _ExtractedBarFields:
    by_field: dict[str, tuple[FieldObservation, ...]]
    valid_mids_by_ts: dict[datetime, float]
    valid_quotes_by_ts: dict[datetime, tuple[float, float]]
    bars_parsed: int
    bars_skipped_invalid_quote: int


def valid_quote_mid(candle: KalshiCandlestick) -> tuple[float, float, float] | None:
    """Return ``(bid, ask, mid)`` when both bid and ask are valid, in ``[0, 1]``, and uncrossed.

    Returns ``None`` whenever ``yes_bid_close`` or ``yes_ask_close`` is missing/null, non-finite,
    outside ``[0, 1]``, crossed (``bid > ask``), or an empty book (bid 0 and ask 1, as on the last
    candle after close). Never fabricates a midpoint from trade price.
    """
    bid = candle.yes_bid_close
    ask = candle.yes_ask_close
    if bid is None or ask is None:
        return None
    if not (math.isfinite(bid) and math.isfinite(ask)):
        return None
    if bid < 0.0 or ask > 1.0 or bid > ask:
        return None
    if bid == 0.0 and ask == 1.0:
        return None
    return (bid, ask, (bid + ask) * 0.5)


def _require_utc(ts: datetime, label: str) -> datetime:
    if ts.tzinfo is None or ts.utcoffset() != timezone.utc.utcoffset(None):
        raise ValueError(f"{label} must be tz-aware UTC, got {ts!r}")
    return ts


def _is_nonnegative_finite(val: float | None) -> bool:
    return val is not None and math.isfinite(val) and val >= 0.0


def _extract_bar_fields(
    home_candles: Sequence[KalshiCandlestick],
    now: datetime,
) -> _ExtractedBarFields:
    dedup_home: dict[datetime, KalshiCandlestick] = {}
    for candle in home_candles:
        ts = _require_utc(candle.end_period_ts, "candle.end_period_ts")
        if ts <= now:
            dedup_home[ts] = candle

    mid_obs: list[FieldObservation] = []
    bid_obs: list[FieldObservation] = []
    ask_obs: list[FieldObservation] = []
    vol_obs: list[FieldObservation] = []
    oi_obs: list[FieldObservation] = []
    valid_mids_by_ts: dict[datetime, float] = {}
    valid_quotes_by_ts: dict[datetime, tuple[float, float]] = {}
    skipped_invalid = 0

    for ts in sorted(dedup_home):
        candle = dedup_home[ts]
        quote = valid_quote_mid(candle)
        if quote is not None:
            bid, ask, mid = quote
            mid_obs.append(FieldObservation(timestamp=ts, value=mid))
            bid_obs.append(FieldObservation(timestamp=ts, value=bid))
            ask_obs.append(FieldObservation(timestamp=ts, value=ask))
            valid_mids_by_ts[ts] = mid
            valid_quotes_by_ts[ts] = (bid, ask)
        else:
            skipped_invalid += 1
            if valid_mids_by_ts:
                # Explicitly break FFILL on missing/crossed minutes so stale quotes never carry.
                mid_obs.append(FieldObservation(timestamp=ts, value=math.nan))
                bid_obs.append(FieldObservation(timestamp=ts, value=math.nan))
                ask_obs.append(FieldObservation(timestamp=ts, value=math.nan))
        if _is_nonnegative_finite(candle.volume) and candle.volume is not None:
            vol_obs.append(FieldObservation(timestamp=ts, value=candle.volume))
        if _is_nonnegative_finite(candle.open_interest) and candle.open_interest is not None:
            oi_obs.append(FieldObservation(timestamp=ts, value=candle.open_interest))

    return _ExtractedBarFields(
        by_field={
            KALSHI_HOME_MID: tuple(mid_obs),
            KALSHI_HOME_BID: tuple(bid_obs),
            KALSHI_HOME_ASK: tuple(ask_obs),
            KALSHI_HOME_VOLUME: tuple(vol_obs),
            KALSHI_HOME_OPEN_INTEREST: tuple(oi_obs),
        },
        valid_mids_by_ts=valid_mids_by_ts,
        valid_quotes_by_ts=valid_quotes_by_ts,
        bars_parsed=len(dedup_home),
        bars_skipped_invalid_quote=skipped_invalid,
    )


def _verify_home_away_pair_sum(
    home_quotes_by_ts: dict[datetime, tuple[float, float]],
    away_candles: Sequence[KalshiCandlestick],
    context: KalshiSportsSeriesContext,
) -> float | None:
    """Cross-check ``home + away ~ 1.0`` across overlapping valid 1m bars.

    Per bar the error is the distance from 1.0 to the sum interval ``[home_bid + away_bid,
    home_ask + away_ask]``, so a wide spread (e.g. 0.04/0.96) cannot fake an inversion while a
    tight quote reduces to ``|home_mid + away_mid - 1.0|`` less its half-spreads.
    """
    errors: list[float] = []
    for candle in away_candles:
        home_quote = home_quotes_by_ts.get(candle.end_period_ts)
        if home_quote is None:
            continue
        away_quote = valid_quote_mid(candle)
        if away_quote is None:
            continue
        away_bid, away_ask, _ = away_quote
        low = home_quote[0] + away_bid
        high = home_quote[1] + away_ask
        errors.append(max(0.0, low - 1.0, 1.0 - high))
    if not errors:
        return None
    min_needed = min(KALSHI_MIN_PAIR_OVERLAP_FOR_CHECK, len(home_quotes_by_ts))
    if len(errors) < min_needed:
        return None
    median_err = statistics.median(errors)
    if median_err > KALSHI_PAIR_SUM_TOLERANCE:
        raise KalshiOrientationError(
            f"Kalshi pair-sum orientation check failed for {context.slug!r} "
            f"(home={context.home_ticker}, away={context.away_ticker}): "
            f"median distance of 1.0 from [home_bid + away_bid, home_ask + away_ask] = "
            f"{median_err:.4f} > "
            f"{KALSHI_PAIR_SUM_TOLERANCE:.4f} across {len(errors)} bars"
        )
    return median_err


def _extract_pregame_snapshots(
    valid_mids_by_ts: dict[datetime, float],
    kickoff: datetime,
    now: datetime,
) -> dict[str, tuple[FieldObservation, ...]]:
    valid_mid_items = sorted(valid_mids_by_ts.items())
    snapshots: dict[str, tuple[FieldObservation, ...]] = {}
    for field_name, offset in KALSHI_PREGAME_SNAPSHOT_OFFSETS:
        snapshot_ts = kickoff - offset
        if now < snapshot_ts:
            snapshots[field_name] = ()
            continue
        lower_bound = snapshot_ts - KALSHI_PREGAME_SNAPSHOT_MAX_LOOKBACK
        chosen_mid: float | None = None
        for bar_ts, mid in valid_mid_items:
            if bar_ts > snapshot_ts:
                break
            if bar_ts >= lower_bound:
                chosen_mid = mid
        snapshots[field_name] = (
            (FieldObservation(timestamp=snapshot_ts, value=chosen_mid),)
            if chosen_mid is not None
            else ()
        )
    return snapshots


def build_kalshi_sports_game_series(
    context: KalshiSportsSeriesContext,
    *,
    home_candles: Sequence[KalshiCandlestick],
    away_candles: Sequence[KalshiCandlestick] | None = None,
) -> KalshiSportsGameSeries:
    """Build strict-PIT 1m BAR series and pre-start EVENT snapshots for one sports game."""
    kickoff = _require_utc(context.kickoff_utc, "kickoff_utc")
    now = _require_utc(context.now_utc, "now_utc")
    if context.away_ticker is not None and context.away_ticker == context.home_ticker:
        raise KalshiOrientationError(
            f"Kalshi home_ticker and away_ticker are identical ({context.home_ticker!r}) "
            f"for {context.slug!r}"
        )

    bar_fields = _extract_bar_fields(home_candles, now)
    pair_err: float | None = None
    if away_candles is not None and context.away_ticker is not None:
        pair_err = _verify_home_away_pair_sum(bar_fields.valid_quotes_by_ts, away_candles, context)

    snapshots = _extract_pregame_snapshots(bar_fields.valid_mids_by_ts, kickoff, now)
    merged = {**bar_fields.by_field, **snapshots}
    ordered = {name: merged[name] for name in KALSHI_SPORTS_ODDS_FIELD_NAMES}
    return KalshiSportsGameSeries(
        observations_by_field=ordered,
        bars_parsed=bar_fields.bars_parsed,
        bars_skipped_invalid_quote=bar_fields.bars_skipped_invalid_quote,
        pair_sum_median_error=pair_err,
    )
