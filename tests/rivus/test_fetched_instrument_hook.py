"""A vendor fetch that returned bars hands its instrument to the installed catalog recorder."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path

import pytest

from rivus.core.market_data.bars import provider
from rivus.core.market_data.bars.coverage_holes import Hole, HoleKind
from rivus.core.market_data.catalog.fetched_instrument_hook import (
    clear_fetched_instrument_recorder,
    set_fetched_instrument_recorder,
)
from rivus.core.market_data.client import Bar as MarketDataBar
from rivus.core.research.features.types import StoredBarSeries

_NOW = datetime(2026, 12, 1, tzinfo=timezone.utc)


@pytest.fixture
def recorded() -> Iterator[list[str]]:
    ids: list[str] = []
    set_fetched_instrument_recorder(ids.append)
    yield ids
    clear_fetched_instrument_recorder()


def _fill(
    monkeypatch: pytest.MonkeyPatch, fetched: list[MarketDataBar] | None
) -> list[MarketDataBar]:
    series = StoredBarSeries("us_equity:NEWCO", "1d", Path("unused"))
    ctx = provider._EnsureContext(series, None, None)
    monkeypatch.setattr(provider, "_active_cooldown", lambda *args: None)
    monkeypatch.setattr(provider, "_hole_closures", lambda *args: None)
    monkeypatch.setattr(provider, "_run_coalesced_topup", lambda *args: fetched)
    monkeypatch.setattr(provider, "_recopy_peer_resolved_topup", lambda *args: None)
    return provider._fill_hole(ctx, Hole(None, _NOW, HoleKind.COLD_MISS, _NOW))


def _sample_bar() -> MarketDataBar:
    return MarketDataBar("us_equity:NEWCO", _NOW, 10.0, 11.0, 9.0, 10.5, 100.0)


def test_fetched_bars_reach_the_recorder(
    monkeypatch: pytest.MonkeyPatch, recorded: list[str]
) -> None:
    bar = _sample_bar()
    assert _fill(monkeypatch, [bar]) == [bar]

    assert recorded == ["us_equity:NEWCO"]


def test_a_hole_a_peer_filled_or_an_empty_fetch_records_nothing(
    monkeypatch: pytest.MonkeyPatch, recorded: list[str]
) -> None:
    _fill(monkeypatch, None)
    _fill(monkeypatch, [])

    assert recorded == []


def test_a_raising_recorder_is_logged_and_does_not_abort_bar_fetch(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def _boom(instrument_id: str) -> None:
        raise RuntimeError(f"catalog down for {instrument_id}")

    set_fetched_instrument_recorder(_boom)
    bar = _sample_bar()
    try:
        with caplog.at_level(logging.WARNING):
            result = _fill(monkeypatch, [bar])
    finally:
        clear_fetched_instrument_recorder()

    assert result == [bar]
    assert any(
        r.levelno == logging.WARNING and r.getMessage() == "fetched_instrument_recorder_failed"
        for r in caplog.records
    )
