#!/usr/bin/env python3
"""A US equity strategy through TradingEngine: NYSE calendar, trades, costs and a result.

    python examples/09_backtest_us_equity.py
    python examples/09_backtest_us_equity.py --symbol AAPL

Real Yahoo Finance US equity daily bars via ``YFinanceEquityBarFetchSource`` (network needed,
no API key; install ``yfinance`` or ``pip install 'agent-trading[adapters]'``). Bars are
split-adjusted and dividend-unadjusted (dividends are omitted).

The rule matches ``examples/07_backtest_a_strategy.py``: hold the stock while the close is above
its 20-day average, hold cash otherwise. ``us_equity:<SYMBOL>`` enforces the NYSE (``XNYS``)
trading calendar and next-bar open fills with explicit fees and slippage. One run of one rule
over one period says nothing about whether it makes money.

The engine trims a 100% buy by the fee so the account never goes past 100%, and logs that each
time; this example shows the note once.

To stay short, the rule keeps its own list of closes and does not read ``ctx``, so the look-ahead
protection of ``DataContext`` does not cover it. ``examples/03`` reads through ``ctx``.
"""

from __future__ import annotations

import argparse
import importlib.util
import logging
import sys
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from decimal import Decimal

from rivus.adapters.local.bootstrap import compose_local
from rivus.core.contracts.portfolio import Portfolio, Trade
from rivus.core.contracts.types import TimestampSemantic
from rivus.core.market_data.bars.bar_builder import FREQUENCY_DELTAS, Bar, Frequency
from rivus.core.market_data.clients.models.bar import Bar as ClientBar
from rivus.core.market_data.fetch.errors import TransientVenueError, VenueRateLimitError
from rivus.core.market_data.fields.data_context import DataContext
from rivus.core.market_data.trading_calendar import MarketCalendar, resolve_market_calendar
from rivus.core.strategies.pipeline.trading_intent import Side, TradingIntent
from rivus.core.trading.engine.collateral_mode import CollateralMode
from rivus.core.trading.engine.config import EngineConfig
from rivus.core.trading.engine.execution.adapter import SimulatedAdapter, SimulatedFillSettings
from rivus.core.trading.engine.risk.pre_trade_limits import default_pre_trade_limits
from rivus.core.trading.engine.trading_engine import TradingEngine

DEFAULT_SYMBOL = "SPY"
START = datetime(2026, 1, 1, tzinfo=timezone.utc)
END = datetime(2026, 12, 1, tzinfo=timezone.utc)
CAPITAL = Decimal("10000")
FEE_BPS, SLIPPAGE_BPS = 10.0, 5.0
SMA_DAYS = 20


class _OnceEach(logging.Filter):
    def __init__(self) -> None:
        super().__init__()
        self.seen: set[str] = set()

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        first = message not in self.seen
        self.seen.add(message)
        return first


class AboveAverage:
    """The strategy: it sees closed bars only, and returns an intent when its mind changes."""

    def __init__(self, instrument: str, days: int = SMA_DAYS) -> None:
        self.instrument = instrument
        self.closes: deque[float] = deque(maxlen=days)
        self.holding = False

    def target_intents(self, ctx: DataContext, portfolio: Portfolio) -> list[TradingIntent]:
        del ctx, portfolio
        full = len(self.closes) == self.closes.maxlen
        want = full and self.closes[-1] > sum(self.closes) / len(self.closes)
        if want == self.holding:
            return []
        self.holding = want
        side, weight = (Side.LONG, Decimal("1")) if want else (Side.FLAT, Decimal("0"))
        return [TradingIntent(self.instrument, side, weight, "above_average")]


@dataclass(frozen=True)
class EquityCurvePoint:
    timestamp: datetime
    strategy_equity: float
    buy_and_hold_equity: float


@dataclass(frozen=True)
class BacktestSummary:
    symbol: str
    instrument: str
    calendar: MarketCalendar
    bars: tuple[ClientBar, ...]
    trades: tuple[tuple[datetime, Decimal, Decimal, Decimal], ...]
    fees: Decimal
    final_equity: Decimal
    strategy_return: float
    buy_and_hold_return: float
    curve: tuple[EquityCurvePoint, ...]


def _parse_symbol(raw: str) -> str:
    symbol = raw.strip().upper()
    if not symbol or not all(ch.isalnum() or ch in ".-" for ch in symbol):
        raise SystemExit(f"Invalid US equity symbol: {raw!r} (expected e.g. SPY, AAPL, BRK-B)")
    return symbol


def _fetch_us_equity_bars(symbol: str, start: datetime, end: datetime) -> list[ClientBar]:
    if importlib.util.find_spec("yfinance") is None:
        raise SystemExit(
            "Missing optional dependency 'yfinance'. Install with:\n"
            "  pip install yfinance\n"
            "  # or: pip install 'agent-trading[adapters]'"
        )
    from rivus.adapters.yfinance.adapter import YFinanceEquityBarFetchSource

    source = YFinanceEquityBarFetchSource()
    try:
        bars = source.fetch_window(f"yfinance_equity:{symbol}", start, end, "1d")
    except (TransientVenueError, VenueRateLimitError, ValueError, OSError) as exc:
        raise SystemExit(f"Could not fetch Yahoo Finance daily bars for {symbol}: {exc}") from exc
    if not bars:
        raise SystemExit(
            f"No daily bars returned for {symbol} between {start:%Y-%m-%d} and {end:%Y-%m-%d}."
        )
    return bars


def _trade_session_date(trade: Trade) -> datetime:
    """NYSE session date of a daily fill (simulated fills carry bar close time)."""
    if trade.timestamp_semantic is TimestampSemantic.BUCKET_CLOSE:
        return trade.timestamp - FREQUENCY_DELTAS[Frequency("1d")]
    return trade.timestamp


def run_backtest(
    symbol: str = DEFAULT_SYMBOL,
    start: datetime = START,
    end: datetime = END,
) -> BacktestSummary:
    """Fetch real US equity daily bars and run the 20-day SMA rule through TradingEngine."""
    compose_local()
    clean_symbol = _parse_symbol(symbol)
    instrument = f"us_equity:{clean_symbol}"
    calendar = resolve_market_calendar(instrument)
    bars = _fetch_us_equity_bars(clean_symbol, start, end)

    strategy = AboveAverage(instrument)
    engine = TradingEngine(
        strategy,
        SimulatedAdapter(
            SimulatedFillSettings(
                fees_taker_bps=FEE_BPS, fees_maker_bps=FEE_BPS, slippage_bps=SLIPPAGE_BPS
            )
        ),
        EngineConfig(
            initial_capital=CAPITAL,
            primary_frequency="1d",
            frequencies=["1d"],
            fees_bps=FEE_BPS,
            slippage_bps=SLIPPAGE_BPS,
            rebalance_band_pct=Decimal("0"),
            min_trade_notional=Decimal("0"),
            # Lets the fee on a 100% order borrow a little cash instead of refusing the order.
            limits=replace(default_pre_trade_limits(), collateral=CollateralMode.MARGIN),
        ),
    )

    first_open = float(bars[0].open)
    curve: list[EquityCurvePoint] = []
    for bar in bars:
        strategy.closes.append(bar.close)
        split_factor = bar.split_factor if bar.split_factor is not None else float("nan")
        engine.process_step(
            [
                Bar(
                    instrument_id=instrument,
                    timestamp=bar.timestamp,
                    frequency=Frequency("1d"),
                    open=bar.open,
                    high=bar.high,
                    low=bar.low,
                    close=bar.close,
                    volume=bar.volume,
                    is_sealed=True,
                    split_factor=split_factor,
                )
            ]
        )
        curve.append(
            EquityCurvePoint(
                timestamp=bar.timestamp,
                strategy_equity=float(engine.portfolio.total_equity),
                buy_and_hold_equity=float(CAPITAL) * (float(bar.close) / first_open),
            )
        )

    engine_result = engine.get_result()
    trades = tuple((_trade_session_date(t), t.quantity, t.price, t.fees) for t in engine.trades)
    fees = sum((t.fees for t in engine.trades), Decimal("0"))
    final_equity = engine_result.final_portfolio.total_equity
    strategy_return = float(final_equity) / float(CAPITAL) - 1.0
    buy_and_hold_return = float(bars[-1].close) / first_open - 1.0
    return BacktestSummary(
        symbol=clean_symbol,
        instrument=instrument,
        calendar=calendar,
        bars=tuple(bars),
        trades=trades,
        fees=fees,
        final_equity=final_equity,
        strategy_return=strategy_return,
        buy_and_hold_return=buy_and_hold_return,
        curve=tuple(curve),
    )


def _configure_logging() -> None:
    logger = logging.getLogger("rivus")
    if any(isinstance(f, _OnceEach) for h in logger.handlers for f in h.filters):
        return
    note = logging.StreamHandler()
    note.setFormatter(logging.Formatter("engine note (shown once): %(message)s"))
    note.addFilter(_OnceEach())
    logger.addHandler(note)


def main(argv: Sequence[str] | None = None) -> BacktestSummary:
    parser = argparse.ArgumentParser(description="Backtest a 20-day SMA rule on US equity bars.")
    parser.add_argument(
        "--symbol",
        default=DEFAULT_SYMBOL,
        help="US equity ticker symbol (default: %(default)s)",
    )
    args = parser.parse_args(argv)
    _configure_logging()
    summary = run_backtest(symbol=args.symbol)
    for timestamp, quantity, price, _ in summary.trades:
        side = "buy " if quantity > 0 else "sell"
        sys.stdout.write(f"{timestamp:%Y-%m-%d} {side} {abs(quantity):.4f} at {price:,.2f}\n")
    first_day = summary.bars[0].timestamp
    last_day = summary.bars[-1].timestamp
    sys.stdout.write(
        f"{len(summary.bars)} {summary.calendar.value} daily bars "
        f"({first_day:%Y-%m-%d} to {last_day:%Y-%m-%d}), "
        f"{len(summary.trades)} trades, fees {summary.fees:,.2f} on {CAPITAL:,}\n"
        f"strategy after costs {summary.strategy_return:+.2%}; "
        f"{summary.symbol} price over the same days {summary.buy_and_hold_return:+.2%} "
        "(dividends omitted)\n"
    )
    return summary


if __name__ == "__main__":
    main()
