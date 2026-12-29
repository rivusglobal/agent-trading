#!/usr/bin/env python3
"""Demo 03: Typed Strategy Pipeline + Inverted BookBuilder Plugin Boundary.

This offline demo requires zero API keys and zero network access. It proves:
1. The source-available core defines the `BookBuilder` and `BookSnapshot` protocols (`book_plugins`)
   with zero dependency on any proprietary order-book implementation. When no plugin
   is installed, `new_book_builder(...)` fails loudly with `RuntimeError`.
2. Any external or proprietary extension can satisfy `BookBuilder` / `BookSnapshot`
   and register via `set_book_plugin(...)` (or a `rivus.book_plugins` entry point).
3. `BarDataProducer` automatically routes `EventType.BOOK_L2` market events through
   the registered `BookBuilder` plugin.
4. A minimal typed `AlphaFamily` reads top-of-book imbalance from those snapshots and
   plugs directly into `rivus_sdk.CrossSectionalStrategy` (`IdentityForecaster` +
   `TopNConstructor`) to emit exact `Decimal` `TradingIntent` objects.
"""

from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
from types import SimpleNamespace
from typing import cast

from rivus.core.contracts.market_event import EventType, MarketEvent
from rivus.core.market_data import book_plugins
from rivus.core.market_data.bars.bar_builder import Frequency
from rivus.core.market_data.fields.data_context import DataContext
from rivus.core.trading.engine.market.bar_data_producer import BarDataProducer
from rivus_sdk import (
    CrossSectionalStrategy,
    IdentityForecaster,
    Portfolio,
    TopNConstructor,
)

T0 = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)
UNIVERSE = ("demo:BTC-USD", "demo:ETH-USD", "demo:SOL-USD", "demo:AVAX-USD")
EXPECTED_STRATEGY_SHA256 = "093a2a53e30da030fdd5e1923754bd20e83aba5b1afa12d178158ac78f0541a3"


# --- 1. Minimal custom BookBuilder + BookSnapshot plugin (inverted dependency) ---


def say(line: str) -> None:
    sys.stdout.write(line + "\n")


@dataclass(frozen=True)
class SimpleL2Snapshot:
    """Immutable top-of-book snapshot satisfying `rivus.core.market_data.fields.book_snapshot`."""

    timestamp: datetime
    bids: tuple[tuple[float, float], ...]
    asks: tuple[tuple[float, float], ...]

    @property
    def is_valid(self) -> bool:
        return bool(self.bids and self.asks and self.bids[0][0] < self.asks[0][0])


class SimpleL2BookBuilder:
    """Minimal BookBuilder plugin converting BOOK_L2 MarketEvents into SimpleL2Snapshot."""

    def __init__(self, instrument_id: str) -> None:
        self.instrument_id = instrument_id

    def apply_update(self, event: MarketEvent) -> SimpleL2Snapshot | None:
        bids = tuple(
            sorted(
                ((float(p), float(sz)) for p, sz in event.payload.get("bids", ())),
                key=lambda level: level[0],
                reverse=True,
            )
        )
        asks = tuple(
            sorted(
                ((float(p), float(sz)) for p, sz in event.payload.get("asks", ())),
                key=lambda level: level[0],
            )
        )
        return SimpleL2Snapshot(timestamp=event.timestamp, bids=bids, asks=asks)


# --- 2. Minimal typed AlphaFamily reading live/replayed book snapshots ---


class BookImbalanceAlphaFamily:
    """Scores every instrument in the active universe by top-of-book depth imbalance."""

    FEATURE_NAME = "l2_depth_imbalance"

    def __init__(self, producer: BarDataProducer) -> None:
        self._producer = producer

    def compute(self, ctx: DataContext) -> dict[str, dict[str, float]]:
        panel: dict[str, dict[str, float]] = {}
        for inst in ctx.universe.active():
            book = self._producer.current_books.get(inst)
            if book is None or not book.is_valid:
                continue
            bid_vol = sum(size for _, size in book.bids)
            ask_vol = sum(size for _, size in book.asks)
            total = bid_vol + ask_vol
            if total <= 0.0:
                continue
            imbalance = (bid_vol - ask_vol) / total
            panel[inst] = {self.FEATURE_NAME: round(imbalance, 8)}
        return panel


def main() -> None:
    book_plugins.clear_book_plugin()

    # Step 1: Prove the local package fails loudly when no book plugin is registered.
    missing_error: str | None = None
    try:
        book_plugins.new_book_builder("demo:BTC-USD")
    except RuntimeError as exc:
        missing_error = str(exc)
    assert missing_error is not None

    # Step 2: Register our typed BookBuilder plugin through the open seam.
    book_plugins.set_book_plugin(SimpleL2BookBuilder, SimpleL2Snapshot)
    try:
        producer = BarDataProducer()

        # Feed deterministic L2 book updates for all 4 instruments.
        book_updates: tuple[tuple[str, list[list[float]], list[list[float]]], ...] = (
            ("demo:BTC-USD", [[95000.0, 8.0], [94995.0, 4.0]], [[95005.0, 2.0], [95010.0, 1.0]]),
            ("demo:ETH-USD", [[3400.0, 5.0], [3399.0, 3.0]], [[3401.0, 4.0], [3402.0, 2.0]]),
            ("demo:SOL-USD", [[190.0, 2.0], [189.5, 1.0]], [[190.5, 6.0], [191.0, 3.0]]),
            ("demo:AVAX-USD", [[42.0, 1.5], [41.9, 1.0]], [[42.1, 7.5], [42.2, 5.0]]),
        )
        for seq, (inst, bids, asks) in enumerate(book_updates, start=1):
            event = MarketEvent(
                event_id=f"l2-{seq}",
                instrument_id=inst,
                event_type=EventType.BOOK_L2,
                payload={"bids": bids, "asks": asks},
                timestamp=T0,
                sequence=seq,
            )
            producer.process_event(event)

        # Step 3: Wire the custom AlphaFamily into rivus_sdk.CrossSectionalStrategy.
        family = BookImbalanceAlphaFamily(producer)
        strategy = CrossSectionalStrategy(
            family=family,
            feature_name=BookImbalanceAlphaFamily.FEATURE_NAME,
            forecaster=IdentityForecaster(),
            constructor=TopNConstructor(n_long=1, n_short=1, gross_exposure=Decimal("1.0")),
        )
        ctx = cast(
            DataContext,
            SimpleNamespace(
                timestamp=T0,
                universe=SimpleNamespace(active=lambda: UNIVERSE),
                bar_grid=SimpleNamespace(bar_frequency=Frequency.H_1),
            ),
        )
        portfolio = Portfolio(timestamp=T0, cash=Decimal("100000"))
        scores = family.compute(ctx)
        intents = strategy.target_intents(ctx, portfolio)
    finally:
        book_plugins.clear_book_plugin()

    serialized = {
        "scores": scores,
        "intents": [
            {
                "instrument_id": intent.instrument_id,
                "side": intent.side.value,
                "target_weight": str(intent.target_weight),
                "reason": intent.reason,
            }
            for intent in intents
        ],
    }
    digest = hashlib.sha256(
        json.dumps(serialized, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    assert digest == EXPECTED_STRATEGY_SHA256

    say("=== Demo 03: Typed Strategy + BookBuilder Plugin Boundary ===")
    say(f"missing_plugin_error : PASS ({missing_error})")
    say(f"book_imbalance_scores: {scores}")
    for intent in serialized["intents"]:
        say(f"  intent: {intent}")
    say(f"strategy_output_sha256: {digest}")


if __name__ == "__main__":
    main()
