"""A release always carries bars: ``TradingEngine.process_step`` raises on an empty step."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from rivus.core.market_data.bars.bar_builder import Bar, Frequency
from rivus.core.trading.realtime.bar_dispatch_barrier import BarDispatchBarrier

START = datetime(2026, 12, 17, 3, 47, 45, tzinfo=timezone.utc)
STEP = timedelta(seconds=15)


def _bar(instrument_id: str, timestamp: datetime) -> Bar:
    return Bar(instrument_id, timestamp, Frequency("15s"), 0.5, 0.5, 0.5, 0.5, 1.0, is_sealed=True)


@pytest.mark.parametrize("survivors", [{"live-a", "live-b"}, set()])
def test_evicting_the_only_pending_instrument_drops_its_step(survivors: set[str]) -> None:
    """A retired game's bar waits for the others, then the instrument goes flat and is evicted."""
    expected = {"retired", "live-a", "live-b"}
    barrier = BarDispatchBarrier(
        primary_instrument_ids_provider=lambda: set(expected),
        primary_frequency="15s",
        timeout=STEP,
    )
    assert barrier.feed([_bar("retired", START)], now=START) == ([], [])
    expected.clear()
    expected.update(survivors)

    releases, late = barrier.feed([], now=START + timedelta(minutes=6))

    assert releases == [] and late == []
    if survivors:
        next_bars = [_bar(name, START + STEP) for name in sorted(survivors)]
        releases, late = barrier.feed(next_bars, now=START + 2 * STEP)
        assert [release.bars for release in releases] == [tuple(next_bars)]
        assert late == []
