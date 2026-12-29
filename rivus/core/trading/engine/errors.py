"""Errors of ``rivus.core.trading.engine``."""

from __future__ import annotations


class WalletPositionsCheckpointActivationMissingError(Exception):
    """A stateful checkpoint child declaring ``positions_wallets`` has no
    ``backtest_batch_parent_start`` (CHECK_7049 N4).

    A is per RUN: a child resuming the parent's portfolio must pin the parent's A. Without the
    parent start it would take its own window start, so it refuses instead.
    """

    def __init__(self) -> None:
        super().__init__(
            "stateful checkpoint child declaring positions_wallets has no "
            "backtest_batch_parent_start: its activation A cannot be the run's"
        )
