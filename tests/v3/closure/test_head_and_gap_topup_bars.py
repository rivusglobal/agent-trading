"""Which bars a hole fetch hands on, and which hole kinds reach one bar further."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from rivus.core.market_data.bars import provider
from rivus.core.market_data.bars.coverage_holes import Hole, HoleKind

END = datetime(2021, 3, 1, tzinfo=timezone.utc)
DAY = timedelta(days=1)


def _fetch(
    monkeypatch: pytest.MonkeyPatch, bar_root: Path, kind: HoleKind
) -> tuple[list[datetime], list[datetime]]:
    """(window ends asked of the vendor, bar times handed on) for a start-filtering vendor."""
    asked: list[datetime] = []

    def vendor(request: provider.LiveBackfillRequest, *_a: object, **_k: object) -> list:
        asked.append(request.end)
        return [SimpleNamespace(timestamp=END + n * DAY) for n in (-3, -2, -1, 0)]

    monkeypatch.setattr(provider, "_fetch_live_backfill_bars_with_retry", vendor)
    monkeypatch.setattr(
        provider, "_refetch_full_history_on_basis_change", lambda _s, bars, **_k: bars
    )
    monkeypatch.setattr(provider, "_cold_store_newest_ts", lambda *_a: END - 3 * DAY)
    monkeypatch.setattr(provider, "_require_contiguous_tail", lambda *_a: None)
    series = provider.StoredBarSeries("tiingo_iex:AAPL", "1d", bar_root)
    bars = provider._fetch_hole_bars(
        provider._EnsureContext(series, None, None), Hole(END - 3 * DAY, END, kind, END)
    )
    return asked, [bar.timestamp for bar in bars]


@pytest.mark.parametrize("kind", [HoleKind.HEAD_TOPUP, HoleKind.GAP_TOPUP])
def test_every_bar_before_the_stored_one_is_handed_on(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, kind: HoleKind
) -> None:
    _, handed = _fetch(monkeypatch, tmp_path, kind)

    assert handed == [END - 3 * DAY, END - 2 * DAY, END - DAY]


@pytest.mark.parametrize("kind", [HoleKind.TAIL_TOPUP, HoleKind.COLD_MISS])
def test_a_hole_with_nothing_stored_after_it_keeps_its_own_window(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, kind: HoleKind
) -> None:
    asked, handed = _fetch(monkeypatch, tmp_path, kind)

    assert asked == [END]
    assert handed[-1] == END
