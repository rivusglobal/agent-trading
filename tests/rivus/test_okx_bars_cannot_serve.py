"""Regression tests for OKX bars code=51001/51014 mapping to SourceCannotServeInstrumentError."""

from __future__ import annotations

import datetime as dt
from contextlib import contextmanager
from typing import Iterator, cast

import pytest

from rivus.adapters.okx.bar_range_backfill.candle import (
    InstrumentUnavailableError,
    OkxHttpCandleSource,
    VenueError,
)
from rivus.adapters.okx.bar_range_backfill.request import Mode
from rivus.adapters.okx.market_data.bars_job import OkxBarsRunContext, run_okx_bars
from rivus.adapters.okx.market_data.bars_ports import OkxBarsPorts
from rivus.adapters.okx.market_data.bars_source import CLIENT_VENUE_BARS
from rivus.core.infra.storage.base import ABSENT_VERSION, StorageBackend
from rivus.core.market_data.catalog.canonical import CanonicalInstrument
from rivus.core.market_data.catalog.schema import AssetClass
from rivus.core.market_data.fields.ingestion.coverage import CatalogInstrumentSnapshot
from rivus.core.market_data.fields.ingestion.errors import (
    BarBackfillError,
    SourceCannotServeInstrumentError,
)
from rivus.core.market_data.fields.ingestion.source_manifest import IngestionRequest

_UTC = dt.timezone.utc
_NOW = dt.datetime(2026, 12, 26, 12, 0, tzinfo=_UTC)
_START = dt.datetime(2026, 12, 20, 0, tzinfo=_UTC)
_END = dt.datetime(2026, 12, 24, 0, tzinfo=_UTC)


class _MemoryCasBackend:
    def __init__(self) -> None:
        self.blobs: dict[str, bytes] = {}

    def read_bytes_with_version(self, key: str) -> tuple[bytes, str]:
        if key not in self.blobs:
            raise FileNotFoundError(key)
        return self.blobs[key], str(len(self.blobs[key]))

    def write_bytes_if_match(self, key: str, data: bytes, expected_version: str) -> str:
        current = str(len(self.blobs[key])) if key in self.blobs else ABSENT_VERSION
        assert expected_version == current
        self.blobs[key] = data
        return str(len(data))

    def write_bytes(self, key: str, data: bytes) -> None:
        self.blobs[key] = data

    def exists(self, key: str) -> bool:
        return key in self.blobs


@contextmanager
def _always_claim(_instrument_id: str, _frequency: str) -> Iterator[bool]:
    yield True


def _snapshot_for(instruments: list[CanonicalInstrument]) -> CatalogInstrumentSnapshot:
    return CatalogInstrumentSnapshot(
        lister=lambda asset_class: [i for i in instruments if i.asset_class is asset_class],
        mark_lister=lambda: [],
    )


@pytest.mark.parametrize("code", ["51001", "51014"])
def test_candle_source_raises_instrument_unavailable_without_retrying(code: str) -> None:
    calls: list[dict[str, str]] = []

    def fake_get(_url: str, params: dict[str, str]) -> tuple[int, object]:
        calls.append(dict(params))
        return 200, {
            "code": code,
            "data": [],
            "msg": "Instrument ID, Instrument ID code, or Spread ID doesn't exist.",
        }

    source = OkxHttpCandleSource(
        http_get=fake_get,
        sleep=lambda _s: None,
        monotonic=lambda: 0.0,
        max_requests=10,
    )

    with pytest.raises(InstrumentUnavailableError) as exc_info:
        source.fetch("XTESTA-USDT-SWAP", _START, _END, "1h")

    assert exc_info.value.okx_inst_id == "XTESTA-USDT-SWAP"
    assert exc_info.value.code == code
    assert len(calls) == 1
    assert source.requests_used == 1


def test_candle_source_keeps_non_unavailable_body_error_as_venue_error() -> None:
    def fake_get(_url: str, _params: dict[str, str]) -> tuple[int, object]:
        return 200, {"code": "51000", "data": [], "msg": "Parameter error"}

    source = OkxHttpCandleSource(
        http_get=fake_get,
        sleep=lambda _s: None,
        monotonic=lambda: 0.0,
        max_requests=10,
    )

    with pytest.raises(VenueError) as exc_info:
        source.fetch("XTESTA-USDT-SWAP", _START, _END, "1h")

    assert not isinstance(exc_info.value, InstrumentUnavailableError)


@pytest.mark.parametrize("code", ["51001", "51014"])
def test_run_okx_bars_maps_okx_unavailable_code_to_cannot_serve_for_stale_xtesta(
    code: str,
) -> None:
    xtesta = CanonicalInstrument(
        instrument_id="XTESTA",
        asset_class=AssetClass.TOKENIZED_EQUITY,
        name="XTESTA",
        exchange="OKX",
        currency="USDT",
        display_name="XTESTA",
        listing_date=dt.date(2026, 12, 20),
    )

    def fake_get(_url: str, params: dict[str, str]) -> tuple[int, object]:
        assert params["instId"] == "XTESTA-USDT-SWAP"
        return 200, {
            "code": code,
            "data": [],
            "msg": "Instrument ID, Instrument ID code, or Spread ID doesn't exist.",
        }

    ports = OkxBarsPorts(
        source_factory=lambda: OkxHttpCandleSource(
            http_get=fake_get,
            sleep=lambda _s: None,
            monotonic=lambda: 0.0,
            max_requests=20,
        ),
        backend=cast(StorageBackend, _MemoryCasBackend()),
        claim=_always_claim,
        snapshot=_snapshot_for([xtesta]),
    )
    events: list[dict[str, object]] = []

    with pytest.raises(SourceCannotServeInstrumentError) as exc_info:
        run_okx_bars(
            Mode.FILL_MISSING,
            IngestionRequest(
                instruments=("XTESTA",),
                window=(dt.date(2026, 12, 20), dt.date(2026, 12, 24)),
                as_of=None,
            ),
            ports=ports,
            context=OkxBarsRunContext(now=_NOW, dry_run=False, events=events),
        )

    assert exc_info.value.client == CLIENT_VENUE_BARS
    assert exc_info.value.instrument_id == "XTESTA"
    assert code in exc_info.value.reason


def test_run_okx_bars_preserves_bar_backfill_error_when_other_instrument_has_real_error() -> None:
    xtesta = CanonicalInstrument(
        instrument_id="XTESTA",
        asset_class=AssetClass.TOKENIZED_EQUITY,
        name="XTESTA",
        exchange="OKX",
        currency="USDT",
        display_name="XTESTA",
        listing_date=dt.date(2026, 12, 20),
    )
    nvda = CanonicalInstrument(
        instrument_id="NVDA-OKX",
        asset_class=AssetClass.TOKENIZED_EQUITY,
        name="NVDA",
        exchange="OKX",
        currency="USDT",
        display_name="NVDA-OKX",
        listing_date=dt.date(2026, 12, 20),
    )

    def fake_get(_url: str, params: dict[str, str]) -> tuple[int, object]:
        if params["instId"] == "XTESTA-USDT-SWAP":
            return 200, {"code": "51001", "data": [], "msg": "Instrument ID doesn't exist"}
        return 200, {"code": "51000", "data": [], "msg": "Parameter error"}

    ports = OkxBarsPorts(
        source_factory=lambda: OkxHttpCandleSource(
            http_get=fake_get,
            sleep=lambda _s: None,
            monotonic=lambda: 0.0,
            max_requests=20,
        ),
        backend=cast(StorageBackend, _MemoryCasBackend()),
        claim=_always_claim,
        snapshot=_snapshot_for([xtesta, nvda]),
    )

    with pytest.raises(BarBackfillError, match="NVDA-USDT-SWAP"):
        run_okx_bars(
            Mode.FILL_MISSING,
            IngestionRequest(
                instruments=("XTESTA", "NVDA-OKX"),
                window=(dt.date(2026, 12, 20), dt.date(2026, 12, 24)),
                as_of=None,
            ),
            ports=ports,
            context=OkxBarsRunContext(now=_NOW, dry_run=False, events=[]),
        )
