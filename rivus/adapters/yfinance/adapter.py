"""yfinance US equity bar fetch source.

``auto_adjust=False`` gives split-adjusted, dividend-unadjusted OHLC (the daily-bar
contract); ``Adj Close`` is ignored. Dev-only: ToS forbid commercial redistribution.
"""

from __future__ import annotations

import functools
import math
from datetime import UTC, datetime
from typing import List

import pandas as pd
import yfinance as yf
from yfinance.exceptions import YFPricesMissingError, YFRateLimitError, YFTickerMissingError

from rivus.adapters.local.http import (
    HTTP_TIMEOUT_SECONDS,
    BarRowTally,
    filter_sort_bars,
    normalize_datetime,
    session_date_at_utc_midnight,
    symbol_from_instrument_id,
)
from rivus.core.market_data.bars.fetch_source import BarFetchSource
from rivus.core.market_data.bars.us_equity_split_factor_backfill import SplitEvent, SplitSchedule
from rivus.core.market_data.clients.constant import SESSION_DATED_FREQUENCIES
from rivus.core.market_data.clients.models.bar import Bar
from rivus.core.market_data.equity_adjustment_resync import DAILY_FREQUENCY
from rivus.core.market_data.fetch.errors import TransientVenueError, VenueRateLimitError

YFINANCE_EQUITY_PROVIDER_NAME = "yfinance_equity"
YFINANCE_STOCK_SPLITS_COLUMN = "Stock Splits"

YFINANCE_INTERVAL_BY_FREQUENCY = {
    "1m": "1m",
    "2m": "2m",
    "5m": "5m",
    "15m": "15m",
    "30m": "30m",
    "1h": "60m",
    "1d": "1d",
    "1w": "1wk",
}

# yfinance's PriceHistory._get_1d_prices (yfinance/scrapers/history.py, installed
# 0.2.66) raises YFPricesMissingError for THREE distinct conditions: a null/
# malformed response body, a response carrying a Yahoo-side `status_code` field,
# or a response missing the expected `chart` payload — and folds the first two
# into the SAME exception class as the third, genuinely-empty-window case. Only
# the `status_code` branch is a real fetch fault (Yahoo returned an explicit
# error), and it stamps `debug_info` with this exact fragment
# (`f"(Yahoo status_code = {data['status_code']})"`) — used below to split it
# back out from the genuine no-data case, matching this adapter's Ticker.history
# real-failure classification.
_YFINANCE_STATUS_CODE_ERROR_FRAGMENT = "Yahoo status_code"


def _split_schedule_from_daily_frame(instrument_id: str, frame: pd.DataFrame) -> SplitSchedule:
    """Build the cumulative ``SplitSchedule`` from Yahoo's ``Stock Splits`` column.

    Yahoo returns ``auto_adjust=False`` daily closes already divided by all splits through today,
    so the daily fetch runs through today (``end=None``) and every split with ``ex_date > bar_date``
    is present in the same response.
    """
    if YFINANCE_STOCK_SPLITS_COLUMN not in frame.columns:
        raise ValueError(
            f"yfinance daily frame for {instrument_id!r} is missing required column "
            f"{YFINANCE_STOCK_SPLITS_COLUMN!r}; cannot derive split_factor"
        )
    events: list[SplitEvent] = []
    for timestamp, raw_ratio in frame[YFINANCE_STOCK_SPLITS_COLUMN].items():
        if pd.isna(raw_ratio):
            continue
        ratio = float(raw_ratio)
        if ratio == 0.0:
            continue
        if not math.isfinite(ratio) or ratio <= 0.0:
            raise ValueError(
                f"yfinance daily frame for {instrument_id!r} has invalid stock split ratio "
                f"{raw_ratio!r} at {timestamp!r}"
            )
        ex_date = session_date_at_utc_midnight(pd.Timestamp(timestamp)).date()
        events.append(SplitEvent(ex_date=ex_date, ratio=ratio))
    return SplitSchedule.from_events(events)


def _bar_from_row(
    instrument_id: str,
    session_dated: bool,
    ts: pd.Timestamp,
    split_factor: float | None,
    row: pd.Series,
) -> Bar:
    # Yahoo labels intraday bars in the exchange zone; the bar contract and validate_bars want UTC.
    return Bar(
        instrument_id=instrument_id,
        timestamp=(
            session_date_at_utc_midnight(ts)
            if session_dated
            else ts.tz_convert(UTC).to_pydatetime()
        ),
        open=float(row["Open"]),
        high=float(row["High"]),
        low=float(row["Low"]),
        close=float(row["Close"]),
        volume=float(row["Volume"]),
        split_factor=split_factor,
    )


class YFinanceEquityBarFetchSource(BarFetchSource):
    """yfinance-backed US equity bar source."""

    def fetch_window(
        self,
        instrument_id: str,
        start: datetime,
        end: datetime,
        frequency: str,
        **kwargs,
    ) -> List[Bar]:
        del kwargs
        interval = YFINANCE_INTERVAL_BY_FREQUENCY.get(frequency)
        if interval is None:
            raise ValueError(f"Unsupported yfinance bar frequency {frequency!r}")
        symbol = symbol_from_instrument_id(instrument_id, YFINANCE_EQUITY_PROVIDER_NAME)
        is_daily = frequency == DAILY_FREQUENCY
        # `yf.download()`'s per-ticker worker swallows every real fetch fault
        # (network error, HTTP error, throttling) into its own `except
        # Exception` and returns an empty DataFrame — the caller can never
        # distinguish a genuine "no bars in this window" result from a fetch
        # that silently failed, which makes
        # yfinance useless as a fallback source. `Ticker.history(...,
        # raise_errors=True)` is yfinance's documented mechanism for
        # propagating real failures as typed exceptions instead.
        #
        # For daily bars, request through today (end=None) with actions=True so
        # every split after ``end`` is present in the same response as the
        # split-adjusted OHLC prices; rows outside [start, end) are filtered out
        # before bar construction.
        try:
            frame = yf.Ticker(symbol).history(
                start=start,
                end=None if is_daily else end,
                interval=interval,
                # Split-adjusted, dividend-unadjusted OHLC (see module docstring).
                auto_adjust=False,
                actions=is_daily,
                raise_errors=True,
                timeout=HTTP_TIMEOUT_SECONDS,
            )
        except YFPricesMissingError as exc:
            if _YFINANCE_STATUS_CODE_ERROR_FRAGMENT in (exc.debug_info or ""):
                # A real Yahoo-side error response (see module-level comment),
                # not a genuinely empty window — must not be silently swallowed
                # as "no bars," which is exactly the yf.download() bug this
                # adapter was switched off of.
                raise TransientVenueError(
                    f"yfinance fetch failed for {symbol!r} ({instrument_id!r}) at "
                    f"{frequency!r}: {exc}"
                ) from exc
            return []
        except YFTickerMissingError:
            # yfinance's own "possibly delisted" signal (covers the
            # YFTzMissingError subclass too) — a genuinely empty window (e.g. a
            # pre-IPO instrument), not a fetch fault.
            return []
        except YFRateLimitError as exc:
            raise VenueRateLimitError(
                f"yfinance rate limited for {symbol!r} ({instrument_id!r}) at {frequency!r}: {exc}"
            ) from exc
        except Exception as exc:  # any other real fetch fault (network/HTTP)
            raise TransientVenueError(
                f"yfinance fetch failed for {symbol!r} ({instrument_id!r}) at {frequency!r}: {exc}"
            ) from exc
        if frame.empty:
            return []

        split_schedule = (
            _split_schedule_from_daily_frame(instrument_id, frame) if is_daily else None
        )
        start_utc = normalize_datetime(start)
        end_utc = normalize_datetime(end)
        session_dated = frequency in SESSION_DATED_FREQUENCIES
        bars: list[Bar] = []
        tally = BarRowTally(YFINANCE_EQUITY_PROVIDER_NAME, instrument_id, frequency)
        for timestamp, row in frame.iterrows():
            ts = pd.Timestamp(timestamp)
            if is_daily:
                bar_ts = session_date_at_utc_midnight(ts)
                if not (start_utc <= bar_ts < end_utc):
                    continue
                split_factor: float | None = (
                    split_schedule.factor_on(bar_ts.date()) if split_schedule is not None else None
                )
            else:
                split_factor = None
            bar = tally.build(
                row,
                functools.partial(_bar_from_row, instrument_id, session_dated, ts, split_factor),
            )
            if bar is not None:
                bars.append(bar)
        tally.finish(bars)
        return filter_sort_bars(bars, start, end)
