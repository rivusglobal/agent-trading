"""A wallet's FULL holdings, pre-activation included, for looking at only."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import ClassVar

from rivus.core.contracts.informational_value import InformationalValue
from rivus.core.market_data.fields.ingestion.wallet.types import WalletPositionsSnapshot


@dataclass(frozen=True)
class InformationalPositionRow:
    """One market of :class:`InformationalWalletPositions`; the fields mirror
    ``WalletPositionSnapshotRow`` but the quantity and the price are opaque."""

    instrument_id: str
    net_yes_shares: InformationalValue
    last_event_ts: datetime
    avg_entry_price: InformationalValue
    redeemable: bool


@dataclass(frozen=True)
class InformationalWalletPositions:
    """What ``ctx.get_wallet_positions(wallet, include_pre_activation=True)`` returns: the
    snapshot's every row, including what the wallet already held before this run's activation
    A. Context and reconciliation only, never a buy instruction: ``informational`` is always
    True, and every quantity and price is an :class:`InformationalValue`, which raises when it
    is sized or priced from. The counters and ``complete`` mean what they mean on
    ``WalletPositionsSnapshot``."""

    informational: ClassVar[bool] = True

    wallet: str
    taken_at: datetime
    rows: tuple[InformationalPositionRow, ...]
    n_unmapped: int
    n_invalid_rows: int
    n_zero_size_rows: int
    n_pending: int

    @property
    def complete(self) -> bool:
        return self.n_pending == 0 and self.n_unmapped == 0

    @classmethod
    def of(cls, snapshot: WalletPositionsSnapshot) -> "InformationalWalletPositions":
        return cls(
            wallet=snapshot.wallet,
            taken_at=snapshot.taken_at,
            rows=tuple(
                InformationalPositionRow(
                    instrument_id=r.instrument_id,
                    net_yes_shares=InformationalValue(r.net_yes_shares),
                    last_event_ts=r.last_event_ts,
                    avg_entry_price=InformationalValue(r.avg_entry_price),
                    redeemable=r.redeemable,
                )
                for r in snapshot.rows
            ),
            n_unmapped=snapshot.n_unmapped,
            n_invalid_rows=snapshot.n_invalid_rows,
            n_zero_size_rows=snapshot.n_zero_size_rows,
            n_pending=snapshot.n_pending,
        )
