"""Tiingo/IEX US equity bar fetch source.

Daily and intraday bars are split-adjusted, dividend-unadjusted; raw prices are never
emitted. A day's split factor comes from the Tiingo daily rows (``_split_adjusted_daily_bars``)
and the IEX bars of that day take the same one, so a day without a published daily bar has no
intraday bars yet. The exception is a ``live_feed`` fetch: today's hours (New York date) are
served as the vendor sends them, unless Tiingo's splits list has an ex-date today.
IEX intraday is the IEX venue only (its volume is a small share of the
market), regular session, on the clock hour: the 09:30-10:00 ET half hour is in no 1h bar.

Tiingo terms of use 1.6: data may be stored only while a paid plan is active, and all of it
must be deleted on cancellation or downgrade.
"""

from __future__ import annotations

import logging
import math
import statistics
from collections import Counter, deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import List, NotRequired, TypedDict, TypeVar

import requests

from rivus.adapters.local.http import (
    US_EQUITY_SESSION_TIMEZONE,
    BarRowSkipReason,
    bar_from_values,
    classify_bar_row_skip_reason,
    date_string_utc,
    filter_sort_bars,
    get_bar_response,
    log_skipped_bar_rows,
    normalize_datetime,
    parse_provider_datetime,
    require_json_array,
    symbol_from_instrument_id,
    vendor_key,
)
from rivus.adapters.tiingo.constant import (
    TIINGO_EOD_PRICES_URL_TEMPLATE,
    TIINGO_SPLITS_URL_TEMPLATE,
)
from rivus.adapters.tiingo.symbol_url import symbol_url
from rivus.core.market_data.bars.delisted_restore import CorporateActionAuditBar
from rivus.core.market_data.bars.fetch_source import BarFetchSource
from rivus.core.market_data.bars.sources.us_equity_bar_source import TIINGO_PAID_PLAN_CONFIRMED
from rivus.core.market_data.clients.models.bar import Bar
from rivus.core.market_data.clients.types import OhlcvValues

TIINGO_IEX_PROVIDER_NAME = "tiingo_iex"
TIINGO_IEX_PRICES_URL_TEMPLATE = "https://api.tiingo.com/iex/{symbol}/prices"
TIINGO_DAILY_FREQUENCY = "1d"
# One IEX answer holds only the newest 10,000 rows and drops the older ones without a word, so
# a long window is asked for in spans that cannot reach that: 10,000 // bars in a session.
TIINGO_INTRADAY_DAYS_PER_REQUEST = {
    "1min": 25,
    "5min": 128,
    "10min": 256,
    "15min": 384,
    "30min": 769,
    "60min": 1400,
}

logger = logging.getLogger(__name__)

_TIINGO_SPLIT_CANCELLED = "c"

# Fields each branch's bar builder reads. Tiingo daily additionally derives the
# split factor from ``adjVolume / volume``, so both must be present and positive.
TIINGO_DAILY_REQUIRED_FIELDS = ("date", "adjVolume", "volume", "open", "high", "low", "close")
TIINGO_DAILY_POSITIVE_VOLUME_FIELDS = ("volume", "adjVolume")
TIINGO_OHLC_FIELDS: tuple[str, str, str, str] = ("open", "high", "low", "close")
TIINGO_DAILY_CARRY_LOOKBACK_DAYS = 35
TIINGO_HALT_CARRY_MIN_CLOSE = 1.0
TIINGO_HALT_CARRY_MIN_PRIOR_RANGE_PCT = 0.005
TIINGO_HALT_CARRY_MIN_PRIOR_DOLLAR_RANGE = 0.03
TIINGO_HALT_CARRY_MIN_PRIOR_VOLUME = 50_000.0
TIINGO_HALT_CARRY_MIN_TRAILING_MEDIAN_VOLUME = 50_000.0
TIINGO_HALT_CARRY_TRAILING_WINDOW = 5
TIINGO_HALT_CARRY_CLOSE_TOL = 1e-6
TIINGO_INTRADAY_REQUIRED_FIELDS = ("date", "open", "high", "low", "close", "volume")
# The IEX endpoint omits ``volume`` unless it is named in ``columns`` (``date`` is
# always returned). Without this every intraday row lacks a required field.
TIINGO_INTRADAY_COLUMNS = ",".join(f for f in TIINGO_INTRADAY_REQUIRED_FIELDS if f != "date")

TIINGO_INTRADAY_RESAMPLE_BY_FREQUENCY = {
    "1m": "1min",
    "5m": "5min",
    "10m": "10min",
    "15m": "15min",
    "30m": "30min",
    "1h": "60min",
}


class _TiingoRow(TypedDict):
    """An EOD or IEX price row; ``adjVolume`` is on EOD rows only."""

    date: str
    open: float
    high: float
    low: float
    close: float
    volume: float
    adjClose: NotRequired[float]
    adjVolume: NotRequired[float]
    splitFactor: NotRequired[float]
    divCash: NotRequired[float]


class _TiingoSplitRow(TypedDict):
    """A corporate-actions split row, as far as it is read."""

    exDate: str
    splitStatus: str


@dataclass(frozen=True)
class TiingoDailyBarObservation:
    """Chronological daily OHLCV observation for halted carry-forward classification."""

    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float
    split_factor: float = 1.0
    div_cash: float = 0.0


@dataclass(frozen=True)
class HaltedCarryForwardDecision:
    """Audit record for one daily observation skipped as a halted carry-forward bar."""

    observation: TiingoDailyBarObservation
    prior_active: TiingoDailyBarObservation
    prior_range_pct: float
    trailing_median_volume: float
    trailing_median_range_pct: float | None = None


_ItemT = TypeVar("_ItemT")


def _is_flat_ohlc(obs: TiingoDailyBarObservation) -> bool:
    values = (obs.open, obs.high, obs.low, obs.close)
    if not all(math.isfinite(value) for value in values):
        return False
    return all(
        math.isclose(
            value,
            obs.close,
            rel_tol=TIINGO_HALT_CARRY_CLOSE_TOL,
            abs_tol=TIINGO_HALT_CARRY_CLOSE_TOL,
        )
        for value in (obs.open, obs.high, obs.low)
    )


def _trailing_non_flat_median_range_pct(
    observations: Sequence[TiingoDailyBarObservation],
) -> float | None:
    window = observations[-TIINGO_HALT_CARRY_TRAILING_WINDOW:]
    if not window:
        return None
    range_pcts: list[float] = []
    for obs in window:
        values = (obs.open, obs.high, obs.low, obs.close, obs.volume)
        if not all(math.isfinite(value) for value in values):
            return None
        if obs.close <= 0.0 or obs.high < obs.low or _is_flat_ohlc(obs):
            return None
        range_pcts.append((obs.high - obs.low) / obs.close)
    median_range_pct = float(statistics.median(range_pcts))
    return median_range_pct if math.isfinite(median_range_pct) else None


def _is_flat_carry_candidate(
    row: TiingoDailyBarObservation,
    last_active: TiingoDailyBarObservation,
) -> bool:
    if normalize_datetime(row.timestamp).date() <= normalize_datetime(last_active.timestamp).date():
        return False
    values = (
        row.open,
        row.high,
        row.low,
        row.close,
        row.volume,
        row.split_factor,
        row.div_cash,
        last_active.open,
        last_active.high,
        last_active.low,
        last_active.close,
        last_active.volume,
    )
    if not all(math.isfinite(value) for value in values):
        return False
    return (
        row.open == row.high == row.low == row.close
        and row.split_factor == 1.0
        and row.div_cash == 0.0
        and math.isclose(
            row.close,
            last_active.close,
            rel_tol=TIINGO_HALT_CARRY_CLOSE_TOL,
            abs_tol=TIINGO_HALT_CARRY_CLOSE_TOL,
        )
    )


def _evaluate_halted_carry_forward(
    row: TiingoDailyBarObservation,
    last_active: TiingoDailyBarObservation | None,
    trailing_active_volumes: Sequence[float],
    *,
    trailing_active_observations: Sequence[TiingoDailyBarObservation] | None = None,
) -> HaltedCarryForwardDecision | None:
    if last_active is None or not trailing_active_volumes:
        return None
    if not _is_flat_carry_candidate(row, last_active):
        return None
    if (
        last_active.close < TIINGO_HALT_CARRY_MIN_CLOSE
        or last_active.volume < TIINGO_HALT_CARRY_MIN_PRIOR_VOLUME
    ):
        return None
    prior_range = last_active.high - last_active.low
    prior_range_pct = prior_range / last_active.close
    if (
        prior_range < TIINGO_HALT_CARRY_MIN_PRIOR_DOLLAR_RANGE
        or prior_range_pct < TIINGO_HALT_CARRY_MIN_PRIOR_RANGE_PCT
    ):
        return None
    obs_window = (
        (last_active,) if trailing_active_observations is None else trailing_active_observations
    )
    trailing_median_range_pct = _trailing_non_flat_median_range_pct(obs_window)
    if (
        trailing_median_range_pct is None
        or trailing_median_range_pct < TIINGO_HALT_CARRY_MIN_PRIOR_RANGE_PCT
    ):
        return None
    window = trailing_active_volumes[-TIINGO_HALT_CARRY_TRAILING_WINDOW:]
    if not all(math.isfinite(volume) for volume in window):
        return None
    trailing_median_volume = float(statistics.median(window))
    if trailing_median_volume < TIINGO_HALT_CARRY_MIN_TRAILING_MEDIAN_VOLUME:
        return None
    return HaltedCarryForwardDecision(
        observation=row,
        prior_active=last_active,
        prior_range_pct=prior_range_pct,
        trailing_median_volume=trailing_median_volume,
        trailing_median_range_pct=trailing_median_range_pct,
    )


def is_halted_carry_forward_row(
    row: TiingoDailyBarObservation,
    last_active: TiingoDailyBarObservation | None,
    trailing_active_volumes: Sequence[float],
    *,
    trailing_active_observations: Sequence[TiingoDailyBarObservation] | None = None,
) -> bool:
    """Return True when ``row`` matches the causal Tiingo halted flat carry-forward predicate."""
    return (
        _evaluate_halted_carry_forward(
            row,
            last_active,
            trailing_active_volumes,
            trailing_active_observations=trailing_active_observations,
        )
        is not None
    )


def _partition_halted_carry_forward(
    items: Sequence[tuple[TiingoDailyBarObservation, _ItemT]],
) -> tuple[list[tuple[TiingoDailyBarObservation, _ItemT]], list[HaltedCarryForwardDecision]]:
    ordered = sorted(items, key=lambda item: _plain_utc_datetime(item[0].timestamp))
    kept: list[tuple[TiingoDailyBarObservation, _ItemT]] = []
    skipped: list[HaltedCarryForwardDecision] = []
    last_active: TiingoDailyBarObservation | None = None
    trailing_active: deque[TiingoDailyBarObservation] = deque(
        maxlen=TIINGO_HALT_CARRY_TRAILING_WINDOW
    )
    for obs, payload in ordered:
        trailing_obs = tuple(trailing_active)
        decision = _evaluate_halted_carry_forward(
            obs,
            last_active,
            tuple(item.volume for item in trailing_obs),
            trailing_active_observations=trailing_obs,
        )
        if decision is not None:
            skipped.append(decision)
            continue
        kept.append((obs, payload))
        if (
            last_active is not None
            and normalize_datetime(obs.timestamp).date()
            == normalize_datetime(last_active.timestamp).date()
            and trailing_active
        ):
            trailing_active[-1] = obs
        else:
            trailing_active.append(obs)
        last_active = obs
    return kept, skipped


def filter_halted_carry_forward_rows(
    rows: Sequence[TiingoDailyBarObservation],
) -> tuple[tuple[TiingoDailyBarObservation, ...], tuple[HaltedCarryForwardDecision, ...]]:
    """Filter halted flat carry-forward rows in chronological order with zero lookahead.

    Returns ``(kept_observations, skipped_decisions)`` sorted chronologically. ``last_active``
    remains pinned to the most recent non-skipped session across multi-day halts.
    """
    kept_pairs, skipped = _partition_halted_carry_forward([(obs, obs) for obs in rows])
    return tuple(obs for obs, _ in kept_pairs), tuple(skipped)


def _plain_utc_datetime(value: datetime) -> datetime:
    normalized = normalize_datetime(value)
    if type(normalized) is datetime:
        return normalized
    return datetime(
        normalized.year,
        normalized.month,
        normalized.day,
        normalized.hour,
        normalized.minute,
        normalized.second,
        normalized.microsecond,
        tzinfo=timezone.utc,
    )


def _padded_daily_start(start_utc: datetime) -> datetime:
    start = _plain_utc_datetime(start_utc)
    min_utc = datetime.min.replace(tzinfo=timezone.utc)
    lookback = timedelta(days=TIINGO_DAILY_CARRY_LOOKBACK_DAYS)
    if start - min_utc <= lookback:
        return min_utc
    return start - lookback


def _optional_row_float(row: Mapping[str, object], field: str, default: float) -> float:
    if field not in row:
        return default
    raw = row[field]
    if isinstance(raw, bool) or not isinstance(raw, int | float):
        return math.nan
    return float(raw)


def _tiingo_row_to_observation(row: _TiingoRow) -> TiingoDailyBarObservation:
    return TiingoDailyBarObservation(
        timestamp=parse_provider_datetime(row["date"]),
        open=float(row["open"]),
        high=float(row["high"]),
        low=float(row["low"]),
        close=float(row["close"]),
        volume=float(row["volume"]),
        split_factor=_optional_row_float(row, "splitFactor", 1.0),
        div_cash=_optional_row_float(row, "divCash", 0.0),
    )


def _row_is_in_window(row: Mapping[str, object], start_utc: datetime, end_utc: datetime) -> bool:
    raw_date = row.get("date")
    if not isinstance(raw_date, str):
        return True
    ts = parse_provider_datetime(raw_date)
    return start_utc <= ts < end_utc


class TiingoIexBarFetchSource(BarFetchSource):
    """Tiingo EOD/IEX-backed US equity bar source."""

    def __init__(
        self,
        api_key: str,
        session: requests.Session | None = None,
        clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    ) -> None:
        if not api_key:
            raise ValueError("TiingoIexBarFetchSource requires api_key")
        self._api_key = vendor_key(api_key)
        self._session = session or requests.Session()
        self._clock = clock
        self._last_daily_audit: tuple[str, datetime, datetime, tuple[_TiingoRow, ...]] | None = None

    def fetch_window(
        self,
        instrument_id: str,
        start: datetime,
        end: datetime,
        frequency: str,
        *,
        live_feed: bool = False,
        **kwargs,
    ) -> List[Bar]:
        """Bars of ``[start, end)``.

        ``live_feed`` is for a caller polling for current prices and not storing them: intraday
        rows of today's session are then served before the day's daily bar is published.
        """
        del kwargs
        symbol = symbol_from_instrument_id(instrument_id, TIINGO_IEX_PROVIDER_NAME)
        # A row matching one of the enumerated ``BarRowSkipReason`` defects is a
        # known-bad vendor observation: it is excluded (no ``Bar`` at all, never a
        # placeholder), leaving the instrument simply without that timestamp, so
        # one defective day cannot fail a whole multi-year window. Any other row
        # failure still raises out of the builders below, unchanged.
        if frequency == TIINGO_DAILY_FREQUENCY:
            daily_rows, skipped_by_reason = self._daily_rows(symbol, start, end)
            self._last_daily_audit = (instrument_id, start, end, daily_rows)
            bars = _split_adjusted_daily_bars(instrument_id, list(daily_rows))
        else:
            resample = TIINGO_INTRADAY_RESAMPLE_BY_FREQUENCY.get(frequency)
            if resample is None:
                raise ValueError(f"Unsupported Tiingo bar frequency {frequency!r}")
            rows = self._intraday_rows(symbol, resample, start, end)
            bars, skipped_by_reason = self._split_adjusted_intraday_bars(
                instrument_id, rows, start, end, live_feed=live_feed
            )
        log_skipped_bar_rows(
            provider_name=TIINGO_IEX_PROVIDER_NAME,
            instrument_id=instrument_id,
            frequency=frequency,
            skipped_by_reason=skipped_by_reason,
        )
        return filter_sort_bars(bars, start, end)

    def _get_rows(self, url: str, params: dict[str, str]) -> list:
        payload: list = get_bar_response(
            self._session,
            TIINGO_IEX_PROVIDER_NAME,
            url,
            params=params,
            headers={"Authorization": f"Token {self._api_key}"},
        ).json()
        require_json_array(TIINGO_IEX_PROVIDER_NAME, payload)
        return payload

    def _daily_rows(
        self, symbol: str, start: datetime, end: datetime
    ) -> tuple[tuple[_TiingoRow, ...], Counter[BarRowSkipReason]]:
        """The usable EOD rows of the window, and why the others were dropped."""
        start_utc = _plain_utc_datetime(start)
        end_utc = _plain_utc_datetime(end)
        fetch_start = _padded_daily_start(start_utc)
        params = {"startDate": date_string_utc(fetch_start), "endDate": date_string_utc(end_utc)}
        candidates: list[tuple[TiingoDailyBarObservation, _TiingoRow]] = []
        skipped: Counter[BarRowSkipReason] = Counter()
        for row in self._get_rows(symbol_url(TIINGO_EOD_PRICES_URL_TEMPLATE, symbol), params):
            reason = classify_bar_row_skip_reason(
                row,
                TIINGO_DAILY_REQUIRED_FIELDS,
                check_positive_volume_fields=TIINGO_DAILY_POSITIVE_VOLUME_FIELDS,
                check_ohlc_fields=TIINGO_OHLC_FIELDS,
            )
            if reason is not None:
                if _row_is_in_window(row, start_utc, end_utc):
                    skipped[reason] += 1
                continue
            candidates.append((_tiingo_row_to_observation(row), row))
        kept_pairs, halt_decisions = _partition_halted_carry_forward(candidates)
        for decision in halt_decisions:
            ts = normalize_datetime(decision.observation.timestamp)
            if start_utc <= ts < end_utc:
                skipped[BarRowSkipReason.HALTED_CARRY_FORWARD] += 1
        start_date, end_date = start_utc.date(), end_utc.date()
        usable = tuple(
            row
            for obs, row in kept_pairs
            if start_date <= normalize_datetime(obs.timestamp).date() <= end_date
        )
        return usable, skipped

    def _intraday_rows(
        self, symbol: str, resample: str, start: datetime, end: datetime
    ) -> list[_TiingoRow]:
        url = symbol_url(TIINGO_IEX_PRICES_URL_TEMPLATE, symbol)
        first, last = normalize_datetime(start).date(), normalize_datetime(end).date()
        span = (
            timedelta(days=TIINGO_INTRADAY_DAYS_PER_REQUEST[resample])
            if TIINGO_PAID_PLAN_CONFIRMED
            else last - first + timedelta(days=1)
        )
        rows: list[_TiingoRow] = []
        while first <= last:
            params = {
                "startDate": first.isoformat(),
                "endDate": min(last, first + span - timedelta(days=1)).isoformat(),
                "resampleFreq": resample,
                "columns": TIINGO_INTRADAY_COLUMNS,
            }
            rows.extend(self._get_rows(url, params))
            first += span
        return rows

    def _split_adjusted_intraday_bars(
        self,
        instrument_id: str,
        rows: list[_TiingoRow],
        start: datetime,
        end: datetime,
        *,
        live_feed: bool,
    ) -> tuple[list[Bar], Counter[BarRowSkipReason]]:
        """IEX rows on the share basis of the daily bar of their day.

        A day with no daily bar has no known factor. Once TIINGO_PAID_PLAN_CONFIRMED it gets no
        intraday bars (on the morning of a split the raw new-basis prices would sit beside
        not-yet-restated ones), except today's on a ``live_feed`` fetch without a split today;
        until then its rows are served as the vendor sends them.
        """
        skipped: Counter[BarRowSkipReason] = Counter()
        if not rows:
            return [], skipped
        symbol = symbol_from_instrument_id(instrument_id, TIINGO_IEX_PROVIDER_NAME)
        daily_rows, _ = self._daily_rows(symbol, start, end)
        factors = {
            bar.timestamp.date(): bar.split_factor
            for bar in _split_adjusted_daily_bars(instrument_id, list(daily_rows))
        }
        start_utc = _plain_utc_datetime(start)
        end_utc = _plain_utc_datetime(end)
        bars: list[Bar] = []
        unpublished: list[Bar] = []
        for row in rows:
            reason = classify_bar_row_skip_reason(
                row,
                TIINGO_INTRADAY_REQUIRED_FIELDS,
                check_ohlc_fields=TIINGO_OHLC_FIELDS,
            )
            if reason is not None:
                if _row_is_in_window(row, start_utc, end_utc):
                    skipped[reason] += 1
                continue
            timestamp = parse_provider_datetime(row["date"])
            split_factor = factors.get(timestamp.date())
            if split_factor is None:
                values = OhlcvValues(
                    row["open"], row["high"], row["low"], row["close"], row["volume"]
                )
                as_sent = bar_from_values(instrument_id, timestamp, values)
                (unpublished if TIINGO_PAID_PLAN_CONFIRMED else bars).append(as_sent)
                continue
            bars.append(
                Bar(
                    instrument_id=instrument_id,
                    timestamp=timestamp,
                    open=float(row["open"]) / split_factor,
                    high=float(row["high"]) / split_factor,
                    low=float(row["low"]) / split_factor,
                    close=float(row["close"]) / split_factor,
                    volume=float(row["volume"]) * split_factor,
                    split_factor=split_factor,
                )
            )
        if unpublished:
            today = self._clock().astimezone(US_EQUITY_SESSION_TIMEZONE).date()
            todays = [
                bar
                for bar in unpublished
                if live_feed
                and start_utc <= bar.timestamp < end_utc
                and bar.timestamp.astimezone(US_EQUITY_SESSION_TIMEZONE).date() == today
            ]
            split_today = bool(todays) and self._splits_on(symbol, today)
            served = [] if split_today else todays
            bars.extend(served)
            logger.info(
                "tiingo_intraday_rows_without_daily_bar",
                extra={
                    "instrument_id": instrument_id,
                    "rows_served_today": len(served),
                    "rows_dropped": len(unpublished) - len(served),
                    "split_today": split_today,
                },
            )
        return bars, skipped

    def _splits_on(self, symbol: str, day: date) -> bool:
        """Whether Tiingo lists a split going ex on ``day``; a failed request raises."""
        rows: list[_TiingoSplitRow] = self._get_rows(
            symbol_url(TIINGO_SPLITS_URL_TEMPLATE, symbol), {"startExDate": day.isoformat()}
        )
        return any(
            row["splitStatus"] != _TIINGO_SPLIT_CANCELLED
            and date.fromisoformat(row["exDate"][:10]) == day
            for row in rows
        )

    def fetch_corporate_action_audit(
        self,
        instrument_id: str,
        start: datetime,
        end: datetime,
    ) -> tuple[CorporateActionAuditBar, ...]:
        """Return raw/adjusted daily fields from Tiingo EOD for corporate-action rebasis audit."""
        start_utc = _plain_utc_datetime(start)
        end_utc = _plain_utc_datetime(end)
        cached = self._last_daily_audit
        if (
            cached is not None
            and cached[0] == instrument_id
            and _plain_utc_datetime(cached[1]) <= start_utc
            and end_utc <= _plain_utc_datetime(cached[2])
        ):
            daily_rows = cached[3]
        else:
            symbol = symbol_from_instrument_id(instrument_id, TIINGO_IEX_PROVIDER_NAME)
            daily_rows, _ = self._daily_rows(symbol, start, end)

        audit_rows: list[CorporateActionAuditBar] = []
        for row in daily_rows:
            raw_date = row.get("date")
            date_str = raw_date if isinstance(raw_date, str) else None
            if date_str is None:
                raise ValueError(
                    f"Tiingo daily row for {instrument_id!r} has non-string date: {raw_date!r}"
                )
            ts = parse_provider_datetime(date_str)
            if not (start_utc <= ts < end_utc):
                continue
            audit_rows.append(
                CorporateActionAuditBar(
                    timestamp=ts,
                    raw_close=_require_audit_float(row, "close", instrument_id=instrument_id),
                    adj_close=_require_audit_float(row, "adjClose", instrument_id=instrument_id),
                    split_factor=_require_audit_float(
                        row, "splitFactor", instrument_id=instrument_id
                    ),
                    div_cash=_require_audit_float(row, "divCash", instrument_id=instrument_id),
                    volume=_require_audit_float(row, "volume", instrument_id=instrument_id),
                    adj_volume=_require_audit_float(row, "adjVolume", instrument_id=instrument_id),
                )
            )
        audit_rows.sort(key=lambda bar: bar.timestamp)
        return tuple(audit_rows)


def _parse_finite_audit_float(raw: object) -> float | None:
    if isinstance(raw, bool) or not isinstance(raw, int | float):
        return None
    value = float(raw)
    return value if math.isfinite(value) else None


def _require_audit_float(row: Mapping[str, object], field: str, *, instrument_id: str) -> float:
    if field not in row:
        raise ValueError(
            f"Tiingo daily row for {instrument_id!r} on {row.get('date')!r} is "
            f"missing required corporate-action audit field {field!r}"
        )
    raw = row[field]
    value = _parse_finite_audit_float(raw)
    if value is None:
        raise ValueError(
            f"Tiingo daily row for {instrument_id!r} on {row.get('date')!r} has "
            f"non-numeric corporate-action audit field {field!r}: {raw!r}"
        )
    return value


def _split_adjusted_daily_bars(instrument_id: str, rows: list[_TiingoRow]) -> list[Bar]:
    """Build split-only-adjusted daily ``Bar``s from Tiingo EOD rows.

    ``adjClose`` also adjusts dividends, so the split factor is ``adjVolume / volume`` (volume
    adjusts for splits only; Tiingo restates it over all history). Both are whole shares, so one
    thin day misstates it: each span between splits takes one factor, the ratio of its summed
    volumes. A span also ends where a day's factor cannot be the span's within one share.
    """
    spans: list[list[_TiingoRow]] = []
    low = high = 0.0
    for row in sorted(rows, key=lambda r: r.get("date", "")):
        for field in ("date", "splitFactor", "adjVolume", "volume", "open", "high", "low", "close"):
            if field not in row:
                raise ValueError(
                    f"Tiingo daily row for {instrument_id!r} is missing required "
                    f"field {field!r}; cannot derive split-adjusted bar"
                )
        volume = float(row["volume"])
        adj_volume = float(row["adjVolume"])
        if volume <= 0.0 or adj_volume <= 0.0:
            raise ValueError(
                f"Tiingo daily row for {instrument_id!r} on {row['date']!r} has "
                f"non-positive volume ({volume}) / adjVolume ({adj_volume}); cannot "
                f"derive the split-adjustment factor"
            )
        day_low, day_high = (adj_volume - 1) / volume, (adj_volume + 1) / volume
        if not spans or float(row["splitFactor"]) != 1.0 or day_low > high or day_high < low:
            spans.append([])
            low, high = day_low, day_high
        else:
            low, high = max(low, day_low), min(high, day_high)
        spans[-1].append(row)
    bars: list[Bar] = []
    for span in spans:
        split_factor = sum(float(r["adjVolume"]) for r in span) / sum(
            float(r["volume"]) for r in span
        )
        bars.extend(
            Bar(
                instrument_id=instrument_id,
                # parse_provider_datetime already returns tz-aware UTC.
                timestamp=parse_provider_datetime(row["date"]),
                open=float(row["open"]) / split_factor,
                high=float(row["high"]) / split_factor,
                low=float(row["low"]) / split_factor,
                close=float(row["close"]) / split_factor,
                volume=float(row["adjVolume"]),
                split_factor=split_factor,
            )
            for row in span
        )
    return bars
