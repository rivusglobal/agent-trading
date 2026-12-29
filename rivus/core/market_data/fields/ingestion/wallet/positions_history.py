"""A wallet's folded positions history, read as of a time."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from typing import Callable

from rivus.core.market_data.fields.ingestion.wallet.errors import WalletPositionsGapError
from rivus.core.market_data.fields.ingestion.wallet.position_snapshot_row import (
    WalletPositionSnapshotRow,
)
from rivus.core.market_data.fields.ingestion.wallet.types import (
    WalletPositionsSnapshot,
    WalletPositionState,
)


def _visible_at(state: WalletPositionState) -> datetime:
    return state.visible_at


@dataclass(frozen=True, eq=False)
class WalletPositionsHistory:
    """``states`` (sorted by ``visible_at``) are the wallet's per-fill states from
    ``history_start``, the first instant the trade history is complete from.
    ``n_unmapped`` counts the markets the wallet traded in this window that are not rows of
    this run (no spec, undated, or outside the run's instruments): a consumer must not read a
    market's absence as an exit, exactly as for a live snapshot that is not ``complete``."""

    wallet: str
    history_start: datetime
    states: tuple[WalletPositionState, ...]
    n_unmapped: int
    _by_instrument: dict[str, tuple[WalletPositionState, ...]] = field(
        init=False, repr=False, compare=False
    )
    # The last answer of ``_held_after`` (a backtest reads forward in time, so consecutive reads
    # between two fills share it); one slot, so it never grows. SINGLE-THREAD ONLY: one engine
    # thread reads a history; concurrent readers would race on the slot.
    _last_held: dict[int, tuple[WalletPositionState, ...]] = field(
        init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        grouped: dict[str, list[WalletPositionState]] = defaultdict(list)
        for state in self.states:
            grouped[state.instrument_id].append(state)
        object.__setattr__(self, "_by_instrument", {k: tuple(v) for k, v in grouped.items()})
        object.__setattr__(self, "_last_held", {})

    def _held_after(self, n_visible: int) -> tuple[WalletPositionState, ...]:
        """The held latest state per instrument among the first ``n_visible`` states."""
        if n_visible not in self._last_held:
            self._last_held.clear()
            self._last_held[n_visible] = self._compute_held_after(n_visible)
        return self._last_held[n_visible]

    def _compute_held_after(self, n_visible: int) -> tuple[WalletPositionState, ...]:
        if n_visible == 0:
            return ()
        cutoff = self.states[n_visible - 1].visible_at
        latest = (
            history[bisect_right(history, cutoff, key=_visible_at) - 1]
            for history in self._by_instrument.values()
            if history[0].visible_at <= cutoff
        )
        return tuple(sorted((s for s in latest if s.held), key=lambda s: s.instrument_id))

    def snapshot_at(
        self, at: datetime, is_resolved: Callable[[str, datetime], bool]
    ) -> WalletPositionsSnapshot:
        """The snapshot a live ``/positions`` read at ``at`` would build from the fills
        visible by then; ``is_resolved(condition_id, at)`` decides ``redeemable``. Raises for
        ``at`` before the history start."""
        if at < self.history_start:
            raise WalletPositionsGapError(
                f"wallet {self.wallet}: positions asked at {at.isoformat()}, before its trade "
                f"history is complete from {self.history_start.isoformat()}"
            )
        n_visible = bisect_right(self.states, at, key=_visible_at)
        rows = tuple(
            WalletPositionSnapshotRow(
                instrument_id=s.instrument_id,
                net_yes_shares=s.net_yes_shares,
                last_event_ts=s.last_event_ts,
                avg_entry_price=s.avg_entry_price,
                redeemable=is_resolved(s.condition_id, at),
            )
            for s in self._held_after(n_visible)
        )
        return WalletPositionsSnapshot(
            wallet=self.wallet,
            taken_at=at,
            rows=rows,
            n_unmapped=self.n_unmapped,
            n_invalid_rows=0,
            n_zero_size_rows=0,
            n_pending=0,
        )

    def holdings_before(self, at: datetime) -> dict[str, Decimal]:
        """Net YES shares per held instrument from the fills visible STRICTLY before ``at``: the
        holdings a run activated at ``at`` treats as pre-existing (a fill
        visible at A itself is post-activation, as for the copied flow). Raises for ``at``
        before the history start."""
        if at < self.history_start:
            raise WalletPositionsGapError(
                f"wallet {self.wallet}: holdings asked before {at.isoformat()}, before its trade "
                f"history is complete from {self.history_start.isoformat()}"
            )
        n_visible = bisect_left(self.states, at, key=_visible_at)
        return {s.instrument_id: s.net_yes_shares for s in self._compute_held_after(n_visible)}
