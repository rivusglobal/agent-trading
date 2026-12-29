"""The positions activation A of a backtest run: the window start, not an empty baseline."""

from __future__ import annotations

from datetime import datetime, timezone

from rivus.core.trading.engine.errors import WalletPositionsCheckpointActivationMissingError


def backtest_activation_instant(window_start: datetime, trading_start: datetime | None) -> datetime:
    """The backtest's A: the window start, or ``trading_start`` when that is later.

    ``trading_start`` is the first instant a decision may place an order; earlier bars are warmup.
    """
    if type(window_start) is not datetime:
        raise TypeError(
            f"backtest window start must be a datetime, got {type(window_start).__name__}"
        )
    if window_start.tzinfo is None:
        raise ValueError("backtest window start has no UTC offset")
    if trading_start is None:
        return window_start
    if type(trading_start) is not datetime:
        raise TypeError(
            f"start_trading_date must be a datetime, got {type(trading_start).__name__}"
        )
    if trading_start.tzinfo is None:
        raise ValueError("start_trading_date has no UTC offset")
    if trading_start > window_start:
        return trading_start
    return window_start


def backtest_run_activation_instant(
    window_start: datetime,
    trading_start: datetime | None,
    checkpoint_child: bool,
    parent_start: str | None,
) -> datetime:
    """The activation instant A of the whole RUN, not one segment.

    A stateful checkpoint child resumes the parent portfolio, so A comes from
    ``backtest_batch_parent_start``; without it
    ``WalletPositionsCheckpointActivationMissingError``. Other runs:
    :func:`backtest_activation_instant`.
    """
    if checkpoint_child:
        if not parent_start:
            raise WalletPositionsCheckpointActivationMissingError()
        window_start = datetime.fromisoformat(parent_start)
        if window_start.tzinfo is None:
            window_start = window_start.replace(tzinfo=timezone.utc)
    return backtest_activation_instant(window_start, trading_start)
