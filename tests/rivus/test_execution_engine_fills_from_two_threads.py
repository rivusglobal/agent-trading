"""Two threads that read the fills of one order at the same time count each fill once."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from decimal import Decimal
from threading import Barrier

from rivus.core.trading.exchange import Fill
from rivus.core.trading.live.execution_engine import ExecutionEngine
from tests.rivus.test_execution_engine_success_needs_id import ORDER, _Answering


class _BothReadAtOnce(_Answering):
    """Answers neither thread before the other one has asked."""

    def __init__(self) -> None:
        super().__init__("venue-1")
        self._both_asked = Barrier(2, timeout=10)

    def get_fills(self, order_id: str) -> list[Fill]:
        self._both_asked.wait()
        at = datetime(2026, 1, 1, tzinfo=timezone.utc)
        return [
            Fill(
                order_id=order_id,
                instrument_id=ORDER.instrument_id,
                quantity=Decimal(size),
                price=Decimal("50000"),
                timestamp=at,
                fill_id=f"fill-{size}",
            )
            for size in ("0.1", "0.2")
        ]


def test_a_fill_read_by_two_threads_is_counted_once() -> None:
    engine = ExecutionEngine(_BothReadAtOnce())

    with ThreadPoolExecutor(2) as threads:
        reads = [threads.submit(engine.get_fills, ORDER.order_id) for _ in range(2)]

    for read in reads:
        assert [fill.quantity for fill in read.result()] == [Decimal("0.1"), Decimal("0.2")]
