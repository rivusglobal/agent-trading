"""The usable holdings of one ``/positions`` read, with what was dropped and counted."""

from __future__ import annotations

from dataclasses import dataclass

from rivus.core.prediction_markets.data.wallet_holding import WalletHolding


@dataclass(frozen=True)
class WalletHoldings:
    """``holdings`` are the usable rows. ``n_invalid_rows`` counts rows dropped for a null or
    non-numeric size or ``avg_price``, an ``avg_price`` outside [0, 1], a bad ``last_event_at``
    or a non-boolean ``redeemable``; ``n_zero_size_rows`` counts rows of size zero
    (a bad row is skipped and counted, never fails the read)."""

    holdings: tuple[WalletHolding, ...]
    n_invalid_rows: int
    n_zero_size_rows: int
