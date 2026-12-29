"""Small value types and enums of ``rivus.core.market_data.fields.ingestion.wallet``."""

from __future__ import annotations

from collections.abc import Callable, Collection
from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import ClassVar, Mapping

from rivus.core.market_data.fields.ingestion.wallet.flow_fill_classification import (
    WalletFlowFillClassification,
)
from rivus.core.market_data.fields.ingestion.wallet.position_snapshot_row import (
    WalletPositionSnapshotRow,
)
from rivus.core.prediction_markets.contracts.prediction_contract import ContractSide
from rivus.core.prediction_markets.contracts.prediction_contract_spec import PredictionContractSpec
from rivus.core.prediction_markets.data.wallet_trade import WalletTrade


@dataclass(frozen=True)
class WalletPositionsActivationReports:
    on_skip: Callable[[str, str], object] | None = None
    on_claimed: Callable[[str], None] | None = None
    on_unfollowed: Callable[[str, str], object] | None = None
    on_followed: Callable[[str], None] | None = None


@dataclass(frozen=True)
class WalletFetchWindow:
    """``wallet``'s fills over UTC days ``[start, end]`` (both inclusive)."""

    wallet: str
    start: date
    end: date


@dataclass(frozen=True)
class WalletFillsWindow:
    """Every ``/activity`` fill of a wallet over the window, oldest first by day, and the
    resolver's answer for their markets (``specs_by_condition`` keyed by lowercased condition
    id). The unmapped-share check has already passed."""

    trades: list[WalletTrade]
    specs_by_condition: Mapping[str, PredictionContractSpec]
    classification: WalletFlowFillClassification


@dataclass(frozen=True)
class WalletLegBook:
    """Held ``size``, average entry price ``avg`` and latest event time ``last`` per
    ``(condition id, side)`` leg; the dicts are updated in place as fills are applied. ``wallet``
    and ``history_start`` name the history in a gap message."""

    wallet: str
    history_start: datetime
    size: dict[tuple[str, ContractSide], Decimal] = field(default_factory=dict)
    avg: dict[tuple[str, ContractSide], Decimal] = field(default_factory=dict)
    last: dict[tuple[str, ContractSide], datetime] = field(default_factory=dict)


@dataclass(frozen=True)
class WalletLegChange:
    """``is_increase`` adds ``size`` at ``price`` (a BUY, or the minted legs of a SPLIT); else
    it removes ``size`` (a SELL, or the burned legs of a MERGE). ``label`` names the source row
    kind in a gap message."""

    timestamp: datetime
    spec: PredictionContractSpec
    condition: str
    side: ContractSide
    is_increase: bool
    size: Decimal
    price: Decimal
    label: str
    transaction_hash: str


@dataclass(frozen=True)
class WalletPositionState:
    """The wallet's state in ONE market right after one fill, in YES-instrument terms, visible
    to a reader from ``visible_at`` on (the fill's bar close plus the Data API settlement lag:
    the same stamp the stored flow uses, so a decision never sees the fill of its own bar).

    The fields mirror ``WalletPositionSnapshotRow`` (what the live ``/positions`` read builds):
    ``held`` is False when every leg is closed (the live read shows no row then; ``net_yes_shares``
    and ``avg_entry_price`` are zero)."""

    visible_at: datetime
    instrument_id: str
    condition_id: str
    held: bool
    net_yes_shares: Decimal
    avg_entry_price: Decimal
    last_event_ts: datetime


@dataclass(frozen=True)
class WalletPositionsSnapshot:
    """``wallet``'s positions as of ``taken_at`` (the instant the read STARTED), one row per
    mapped market, sorted by instrument id. Everything not in ``rows`` is counted, never
    silently dropped: ``n_unmapped`` held markets with no usable spec (Gamma did not return,
    undated, or skipped), ``n_invalid_rows`` API rows with an unusable value,
    ``n_zero_size_rows`` rows of size zero. ``n_pending`` held markets this read did not even
    ask Gamma about (the per-read throttle): they are in ``n_unmapped`` too and resolve on the
    following reads.

    ``complete`` is True only when ``n_pending`` and ``n_unmapped`` are both zero, i.e. every held
    market has been asked about AND became a row. A consumer may read a market's ABSENCE from
    ``rows`` as "the wallet exited it" only when ``complete``; otherwise absence may mean "not
    resolved yet" or "cannot be mapped" (an unmappable market is retried after the TTL).

    ``ctx.get_wallet_positions(wallet)`` returns this type with only the part of each holding
    opened or changed since this run's activation A (see
    ``activation_relative_snapshot``); ``informational`` is False. The full holdings come only
    as ``InformationalWalletPositions``."""

    informational: ClassVar[bool] = False

    wallet: str
    taken_at: datetime
    rows: tuple[WalletPositionSnapshotRow, ...]
    n_unmapped: int
    n_invalid_rows: int
    n_zero_size_rows: int
    n_pending: int

    @property
    def complete(self) -> bool:
        return self.n_pending == 0 and self.n_unmapped == 0


@dataclass(frozen=True)
class WalletStageRequest:
    """``window`` is UTC days, inclusive; ``today`` bounds it; history is written under ``root``."""

    wallets: Collection[str]
    window: tuple[date, date]
    run_instruments: frozenset[str]
    root: Path
    today: date
