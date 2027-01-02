"""A head or gap top-up reaches the bar that touches the stored coverage.

Coverage counts bar starts, the vendor window bar closes; without the extra bar width OKX 1d
series lost 2021-02-28, 2021-05-30 and 2026-04-30 and the ledger recorded them as held.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from rivus.core.market_data.bars import provider
from rivus.core.market_data.bars.coverage_holes import Hole, HoleKind

STORED_HEAD = datetime(2021, 3, 1, tzinfo=timezone.utc)
DAY = timedelta(days=1)


@pytest.mark.parametrize("kind", [HoleKind.HEAD_TOPUP, HoleKind.GAP_TOPUP])
def test_the_bar_before_the_stored_coverage_is_fetched(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, kind: HoleKind
) -> None:
    starts = [STORED_HEAD + n * DAY for n in range(-4, 3)]
    fetched: list[datetime] = []

    def _vendor(request: provider.LiveBackfillRequest, *_a: object, **_k: object) -> list:
        assert request.start is not None
        # The vendor clients' window: [start, end) on the bar's close instant.
        fetched.extend(s for s in starts if request.start <= s + DAY < request.end)
        return []

    monkeypatch.setattr(provider, "_fetch_live_backfill_bars_with_retry", _vendor)
    monkeypatch.setattr(
        provider, "_refetch_full_history_on_basis_change", lambda _s, bars, **_k: bars
    )
    series = provider.StoredBarSeries("okx_perp:BTC-USDT-SWAP", "1d", tmp_path)
    provider._fetch_hole_bars(
        provider._EnsureContext(series, None, None),
        Hole(STORED_HEAD - 3 * DAY, STORED_HEAD, kind, STORED_HEAD),
    )

    assert fetched == [STORED_HEAD - n * DAY for n in (4, 3, 2, 1)]


@pytest.mark.parametrize("kind", [HoleKind.HEAD_TOPUP, HoleKind.GAP_TOPUP])
def test_a_vendor_returning_only_the_stored_bar_has_nothing_for_the_hole(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, kind: HoleKind
) -> None:
    # Equity clients filter [start, end) on the bar's start, so the wider window reaches it.
    stored = SimpleNamespace(timestamp=STORED_HEAD)
    monkeypatch.setattr(
        provider, "_fetch_live_backfill_bars_with_retry", lambda *_a, **_k: [stored]
    )
    series = provider.StoredBarSeries("tiingo_iex:AAPL", "1d", tmp_path)

    with pytest.raises(provider.NoBarsAvailableError):
        provider._fetch_hole_bars(
            provider._EnsureContext(series, None, None),
            Hole(STORED_HEAD - 3 * DAY, STORED_HEAD, kind, STORED_HEAD),
        )


@pytest.mark.parametrize("kind", [HoleKind.COLD_MISS, HoleKind.TAIL_TOPUP])
@pytest.mark.parametrize("vendor_filter", ["close", "start"])
def test_continuous_1h_month_end_fetches_the_2300_utc_bar_and_drops_next_month_start(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, kind: HoleKind, vendor_filter: str
) -> None:
    month_start = datetime(2021, 5, 1, 0, tzinfo=timezone.utc)
    month_end = datetime(2021, 6, 1, 0, tzinfo=timezone.utc)
    hour = timedelta(hours=1)
    # Full 31-day May 2021 (744 hours: 00:00 May 1 .. 23:00 May 31) plus the June 1 00:00 bar.
    all_starts = [month_start + i * hour for i in range(745)]
    asked: list[datetime] = []

    def _vendor(request: provider.LiveBackfillRequest, *_a: object, **_k: object) -> list:
        assert request.start is not None
        asked.append(request.end)
        if vendor_filter == "close":
            # Bar-close half-open window [start, end): matches OKXClient.get_deep_historical_bars.
            return [
                SimpleNamespace(timestamp=s)
                for s in all_starts
                if request.start <= s + hour < request.end
            ]
        # Bar-start half-open window [start, end): returns the June 1 00:00 bar too.
        return [
            SimpleNamespace(timestamp=s) for s in all_starts if request.start <= s < request.end
        ]

    monkeypatch.setattr(provider, "_fetch_live_backfill_bars_with_retry", _vendor)
    monkeypatch.setattr(
        provider, "_refetch_full_history_on_basis_change", lambda _s, bars, **_k: bars
    )
    monkeypatch.setattr(provider, "_cold_store_newest_ts", lambda *_a: month_start)
    monkeypatch.setattr(provider, "_require_contiguous_tail", lambda *_a: None)
    monkeypatch.setattr(provider, "_now_utc", lambda: datetime(2021, 6, 3, 0, tzinfo=timezone.utc))
    series = provider.StoredBarSeries("okx_perp:BTC-USDT-SWAP", "1h", tmp_path)

    bars = provider._fetch_hole_bars(
        provider._EnsureContext(series, None, None),
        Hole(month_start, month_end, kind, month_end - hour),
    )

    assert asked == [month_end + hour]
    assert len(bars) == 744
    assert bars[0].timestamp == month_start
    assert bars[-1].timestamp == datetime(2021, 5, 31, 23, tzinfo=timezone.utc)


def test_continuous_1h_tail_inside_immutability_lag_keeps_its_window_end(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    now = datetime(2026, 12, 10, 12, tzinfo=timezone.utc)
    end = datetime(2026, 12, 10, 1, tzinfo=timezone.utc)
    start = end - timedelta(hours=6)
    asked: list[datetime] = []

    def _vendor(request: provider.LiveBackfillRequest, *_a: object, **_k: object) -> list:
        asked.append(request.end)
        return [SimpleNamespace(timestamp=start)]

    monkeypatch.setattr(provider, "_fetch_live_backfill_bars_with_retry", _vendor)
    monkeypatch.setattr(
        provider, "_refetch_full_history_on_basis_change", lambda _s, bars, **_k: bars
    )
    monkeypatch.setattr(provider, "_cold_store_newest_ts", lambda *_a: start)
    monkeypatch.setattr(provider, "_require_contiguous_tail", lambda *_a: None)
    monkeypatch.setattr(provider, "_now_utc", lambda: now)
    series = provider.StoredBarSeries("okx_perp:BTC-USDT-SWAP", "1h", tmp_path)

    provider._fetch_hole_bars(
        provider._EnsureContext(series, None, None),
        Hole(start, end, HoleKind.TAIL_TOPUP, end - timedelta(hours=1)),
    )

    assert asked == [end]
