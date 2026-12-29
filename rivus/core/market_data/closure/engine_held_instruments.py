"""The instruments one engine holds right now, read from its durable state."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

from rivus.core.contracts.portfolio import Portfolio, Trade
from rivus.core.contracts.portfolio import apply_split as _apply_split
from rivus.core.contracts.portfolio import apply_trade as _apply_trade
from rivus.core.trading.live.io import require_live_io


def engine_held_instruments(state_dir: Path) -> frozenset[str]:
    """Instruments with a non-zero position after every trade and split of the engine's log.

    This is the book the engine itself restores on restart (``recover_state``), so the
    launch-time universe and the restored book can never disagree about what is held. An empty or
    absent state directory holds nothing.
    """
    with require_live_io().open_state_store(state_dir) as state:
        events = state.recover_wal_events()
    if not events:
        return frozenset()
    book = Portfolio(timestamp=events[0].timestamp, cash=Decimal("0"))
    for event in events:
        if isinstance(event, Trade):
            book = _apply_trade(book, event, event.timestamp)
        else:
            book = _apply_split(book, event.instrument_id, event.ratio)
    return frozenset(i for i, p in book.positions.items() if p.quantity != 0)
