"""A Gamma series walk cut short by HTTP 422 must not be cached as the complete date, and a
range invalidation drops only the dates it is asked to."""

from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace

from rivus.adapters.polymarket.discovery import spec_discovery as psd
from rivus.adapters.polymarket.discovery.types import GammaSeriesWalkTermination
from rivus.core.prediction_markets.discovery.types import IntradayBackfillRange

DAY = datetime(2026, 5, 1, tzinfo=timezone.utc)


def _discovery(monkeypatch, series_markets, termination, exact_markets):
    disc = psd.PolymarketSpecDiscovery.__new__(psd.PolymarketSpecDiscovery)
    monkeypatch.setattr(
        disc, "_client", SimpleNamespace(is_connected=True, _session=object()), raising=False
    )
    monkeypatch.setattr(disc, "_storage", object(), raising=False)
    monkeypatch.setattr(
        psd.PolymarketSpecDiscovery,
        "_fetch_gamma_event_markets_by_series_slug",
        staticmethod(lambda session, walk: (series_markets, termination)),
    )
    monkeypatch.setattr(
        psd.PolymarketSpecDiscovery,
        "_fetch_gamma_event_markets_by_slug",
        staticmethod(lambda session, slug: exact_markets.get(slug, [])),
    )
    monkeypatch.setattr(
        disc,
        "_filter_and_parse_markets",
        lambda raw: [SimpleNamespace(instrument_id=m) for m in dict.fromkeys(raw)],
    )
    monkeypatch.setattr(psd, "_merge_specs_best_effort", lambda *a, **k: None)
    return disc


def _fetch(disc):
    return disc._backfill_intraday_direction_specs_include_closed(
        underlying="BTC", duration_minutes=15, start=DAY, end=DAY.replace(hour=1)
    )


def test_422_mid_walk_recovers_the_missing_markets_via_exact_slugs(monkeypatch) -> None:
    ts = int(DAY.timestamp())
    disc = _discovery(
        monkeypatch,
        ["a"],
        GammaSeriesWalkTermination.HTTP_422,
        {f"btc-updown-15m-{ts + 900}": ["b"]},
    )

    result = _fetch(disc)

    assert sorted(s.instrument_id for s in result.specs) == ["a", "b"]
    assert result.fallback_walk_ran


def test_a_clean_walk_with_specs_does_not_run_the_exact_slug_fallback(monkeypatch) -> None:
    disc = _discovery(monkeypatch, ["a"], GammaSeriesWalkTermination.EXHAUSTED_CLEAN, {})

    result = _fetch(disc)

    assert [s.instrument_id for s in result.specs] == ["a"]
    assert not result.fallback_walk_ran


def test_range_invalidation_drops_only_dates_below_the_expected_count(monkeypatch) -> None:
    disc = psd.PolymarketSpecDiscovery.__new__(psd.PolymarketSpecDiscovery)
    cached = {1: ["x"] * 96, 2: ["x"] * 40, 3: None}
    dropped: list[int] = []
    monkeypatch.setattr(disc, "_load_intraday_backfill_cache", lambda u, d, day: cached[day.day])
    monkeypatch.setattr(
        disc, "invalidate_intraday_backfill_cache", lambda u, d, day: dropped.append(day.day)
    )
    span = IntradayBackfillRange(
        underlying="BTC", duration_minutes=15, start=DAY, end=DAY.replace(day=3)
    )

    assert disc.invalidate_intraday_backfill_range(span, below_spec_count=96) == 1
    assert dropped == [2]

    dropped.clear()
    assert disc.invalidate_intraday_backfill_range(span, below_spec_count=None) == 2
    assert dropped == [1, 2]
