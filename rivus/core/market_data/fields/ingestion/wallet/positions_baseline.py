"""A followed wallet's holdings at this run's activation A, and a snapshot cut to its post-A part
(the rule is in ``wallet_positions_activation``'s module docstring)."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime
from decimal import Decimal
from typing import Mapping

from rivus.core.market_data.fields.ingestion.wallet.types import WalletPositionsSnapshot

_ZERO = Decimal("0")


@dataclass(frozen=True)
class WalletPositionsBaseline:
    """``instant`` is this run's A for one wallet; ``net_yes_shares`` its signed YES holdings
    per instrument at A (an instrument not in it held nothing)."""

    instant: datetime
    net_yes_shares: Mapping[str, Decimal]

    def __post_init__(self) -> None:
        if type(self.instant) is not datetime:
            raise TypeError(
                f"positions activation must be a datetime, got {type(self.instant).__name__}"
            )
        if self.instant.tzinfo is None:
            raise ValueError("positions activation has no UTC offset")


def post_activation_shares(at_activation: Decimal, now: Decimal) -> Decimal:
    """The signed part of ``now`` the wallet opened or changed since A (module docstring)."""
    if at_activation > 0:
        if now > at_activation:
            return now - at_activation
        return now if now < 0 else _ZERO
    if at_activation < 0:
        if now < at_activation:
            return now - at_activation
        return now if now > 0 else _ZERO
    return now


def activation_relative_snapshot(
    snapshot: WalletPositionsSnapshot, baseline: WalletPositionsBaseline
) -> WalletPositionsSnapshot:
    """``snapshot`` with each row's ``net_yes_shares`` cut to its post-A part; a row with no
    post-A part is dropped. ``avg_entry_price`` stays the venue's average over the whole
    holding (a snapshot cannot attribute a price to the post-A part)."""
    rows = []
    for row in snapshot.rows:
        shares = post_activation_shares(
            baseline.net_yes_shares.get(row.instrument_id, _ZERO), row.net_yes_shares
        )
        if shares != 0:
            rows.append(replace(row, net_yes_shares=shares))
    return replace(snapshot, rows=tuple(rows))
