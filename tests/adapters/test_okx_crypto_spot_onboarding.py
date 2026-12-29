"""OKX 33-pair crypto spot seed, volume units, 1h/1d bar backfill, and zero-funding proofs."""

from __future__ import annotations

import contextlib
import datetime as dt
import io
from decimal import Decimal
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose

from rivus.adapters.gate.catalog_seed import load_gate_tokenized_equity_seed
from rivus.adapters.hyperliquid.catalog_seed import load_hyperliquid_tokenized_equity_seed
from rivus.adapters.lighter.catalog_seed import load_lighter_tokenized_equity_seed
from rivus.adapters.local.storage.local_file_backend_adapter import LocalFileBackend
from rivus.adapters.okx.bar_range_backfill import constant as bar_c
from rivus.adapters.okx.bar_range_backfill import shards
from rivus.adapters.okx.bar_range_backfill.candle import OkxHttpCandleSource, parse_candle
from rivus.adapters.okx.bar_range_backfill.request import Mode, RangeBackfillRequest, RequestError
from rivus.adapters.okx.bar_range_backfill.run import (
    ExitCode,
    InstrumentReport,
    MonthStatus,
    RunManifest,
    run,
    shard_key,
)
from rivus.adapters.okx.bar_range_backfill.types import BarCoverageRecord, RunPorts
from rivus.adapters.okx.catalog_seed import (
    OKX_SPOT_PREFIX,
    load_okx_broad_crypto_seed,
    load_okx_catalog_seed,
    load_okx_commodity_seed,
    load_okx_crypto_spot_seed,
    load_okx_seed,
    load_okx_tokenized_equity_seed,
    okx_catalog_symbol,
    okx_spot_canonical_symbol_from_tail,
    okx_spot_fetch_id_for_symbol,
)
from rivus.adapters.okx.client import OKXClient
from rivus.adapters.okx.descriptor import OKX_DESCRIPTOR
from rivus.adapters.okx.market_data.bars_job import (
    OkxBarsRunContext,
    instrument_id_for,
    run_okx_bars,
)
from rivus.adapters.okx.market_data.bars_ports import OkxBarsPorts
from rivus.adapters.okx.market_data.bars_source import OKX_BARS_COVERAGE
from rivus.adapters.okx.volume_units import (
    okx_base_unit_volumes,
    okx_candle_base_volume,
    okx_candle_base_volume_or_none,
    okx_candle_quote_volume,
    okx_trade_base_size,
)
from rivus.core.contracts.venue.descriptor import (
    VenueDescriptorRegistry,
    require_venue_descriptors,
    set_venue_descriptors,
)
from rivus.core.infra.storage.base import ABSENT_VERSION, StorageBackend
from rivus.core.market_data.bars.volume_units import VolumeReferenceColumns
from rivus.core.market_data.catalog import seed_data
from rivus.core.market_data.catalog.canonical import (
    CanonicalInstrument,
    CatalogSymbolRule,
    canonical_symbol,
    require_catalog_symbol_rule,
    set_catalog_symbol_rule,
)
from rivus.core.market_data.catalog.ingest_mark import IngestMark
from rivus.core.market_data.catalog.schema import AssetClass
from rivus.core.market_data.catalog.seed_data import load_a_share_seed, load_us_equity_seed
from rivus.core.market_data.catalog.store import CatalogStore
from rivus.core.market_data.catalog.types import IngestFrequency
from rivus.core.market_data.fields.ingestion.coverage import CatalogInstrumentSnapshot
from rivus.core.market_data.fields.ingestion.source_manifest import IngestionRequest
from rivus.core.market_data.funding_types import FundingRate
from rivus.core.trading.engine.perp_funding import PerpFundingLedger, is_funded_perp

needs_a_share_seed = pytest.mark.skipif(
    not seed_data._A_SHARE_SEED_CSV.is_file(), reason="data file not distributed in the public copy"
)

_TIER1 = (
    "BTC",
    "ETH",
    "SOL",
    "DOGE",
    "XRP",
    "AAVE",
    "ADA",
    "ATOM",
    "AVAX",
    "BCH",
    "COMP",
    "DOT",
    "ETC",
    "LINK",
    "LTC",
    "SHIB",
    "UNI",
)
_TIER2 = (
    "1INCH",
    "AGLD",
    "ALGO",
    "APE",
    "API3",
    "APT",
    "AXS",
    "BAND",
    "BAT",
    "BICO",
    "CELO",
    "CFX",
    "CHZ",
    "CRO",
    "CRV",
    "DYDX",
)
_ALL_33_BASES = _TIER1 + _TIER2
_NOW = dt.datetime(2026, 12, 13, 12, 0, tzinfo=dt.timezone.utc)


class _MemoryCasStore:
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


@needs_a_share_seed
def test_okx_crypto_spot_seed_has_33_unique_non_colliding_pairs_and_verified_dates() -> None:
    entries = load_okx_crypto_spot_seed()
    assert len(entries) == 33
    assert tuple(e.symbol for e in entries) == tuple(f"{b}-SPOT" for b in _ALL_33_BASES)
    assert tuple(e.inst_id for e in entries) == tuple(f"{b}-USDT" for b in _ALL_33_BASES)

    # Every listing date is a real ISO date prior to the 2023-01-01 backfill floor.
    for entry in entries:
        listed = dt.date.fromisoformat(entry.hint_start)
        assert dt.date(2021, 1, 1) <= listed < dt.date(2023, 1, 1)

    by_symbol = {e.symbol: e for e in entries}
    assert by_symbol["BTC-SPOT"].hint_start == "2021-01-29"
    assert by_symbol["SHIB-SPOT"].hint_start == "2021-05-08"
    assert by_symbol["APE-SPOT"].hint_start == "2022-03-17"
    assert by_symbol["APT-SPOT"].hint_start == "2022-10-18"
    assert by_symbol["DYDX-SPOT"].hint_start == "2021-09-08"

    existing_symbols = (
        {e.symbol for e in load_us_equity_seed()}
        | {e.symbol for e in load_a_share_seed()}
        | {e.symbol for e in load_okx_seed()}
        | {okx_catalog_symbol(e.symbol) for e in load_okx_broad_crypto_seed()}
        | {okx_catalog_symbol(e.symbol) for e in load_okx_commodity_seed()}
        | {okx_catalog_symbol(e.symbol) for e in load_okx_tokenized_equity_seed()}
        | {e.symbol for e in load_hyperliquid_tokenized_equity_seed()}
        | {e.symbol for e in load_gate_tokenized_equity_seed()}
        | {e.symbol for e in load_lighter_tokenized_equity_seed()}
    )
    spot_symbols = {e.symbol for e in entries}
    assert spot_symbols.isdisjoint(existing_symbols)
    assert load_okx_catalog_seed().crypto_spots == entries


def test_okx_spot_id_resolution_round_trips_distinct_from_perps_and_tokenized_equities() -> None:
    original_rule = require_catalog_symbol_rule()
    set_catalog_symbol_rule(
        CatalogSymbolRule(
            prefixes=frozenset({"okx", "okx_perp", "binance_spot"}),
            alias=okx_catalog_symbol,
            resolvers_by_prefix={OKX_SPOT_PREFIX: okx_spot_canonical_symbol_from_tail},
        )
    )
    try:
        for base in _ALL_33_BASES:
            spot_symbol = f"{base}-SPOT"
            fetch_id = f"okx_spot:{base}-USDT"
            assert okx_spot_fetch_id_for_symbol(spot_symbol) == fetch_id
            assert instrument_id_for(spot_symbol) == fetch_id
            assert canonical_symbol(fetch_id) == spot_symbol
            assert canonical_symbol(f"okx_perp:{base}-USDT-SWAP") != spot_symbol

        assert canonical_symbol("okx_spot:XSPCX-USDT") == "XSPCX"
        assert canonical_symbol("okx_spot:UNSEEDED-USDT") == "UNSEEDED"
        assert okx_spot_fetch_id_for_symbol("BTC") is None
    finally:
        set_catalog_symbol_rule(original_rule)


def test_okx_spot_candle_volume_units_keep_base_in_idx5_not_quote_idx6(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # OKX SPOT BTC-USDT candle shape: idx 5 = base BTC, idx 6 = quote USDT, idx 7 = quote USDT.
    spot_row = [
        "1797120000000",
        "50000",
        "51000",
        "49000",
        "50500",
        "2000.5",
        "101025250",
        "101025250",
        "1",
    ]
    swap_row = [
        "1797120000000",
        "50000",
        "51000",
        "49000",
        "50500",
        "3000000",
        "30000",
        "1515000000",
        "1",
    ]

    assert okx_candle_base_volume("okx_spot:BTC-USDT", spot_row) == pytest.approx(2000.5)
    assert okx_candle_base_volume_or_none("okx_spot:BTC-USDT", spot_row) == pytest.approx(2000.5)
    assert okx_candle_quote_volume(spot_row) == pytest.approx(101025250)

    assert okx_candle_base_volume("okx_perp:BTC-USDT-SWAP", swap_row) == pytest.approx(30000)
    assert okx_candle_base_volume_or_none("okx_perp:BTC-USDT-SWAP", swap_row) == pytest.approx(
        30000
    )

    candle_spot, confirmed_spot = parse_candle(spot_row, is_spot=True)
    assert confirmed_spot is True
    assert candle_spot.volume == pytest.approx(2000.5)
    assert candle_spot.base_volume == pytest.approx(2000.5)
    assert candle_spot.quote_volume == pytest.approx(101025250)

    candle_swap, confirmed_swap = parse_candle(swap_row, is_spot=False)
    assert confirmed_swap is True
    assert candle_swap.volume == pytest.approx(3000000)
    assert candle_swap.base_volume == pytest.approx(30000)
    assert candle_swap.quote_volume == pytest.approx(1515000000)

    # OKXClient._fetch_history_candles populates Bar.volume and Bar.base_volume in base coins.
    class _FakeResponse:
        status_code = 200
        headers: dict[str, str] = {}

        def json(self) -> dict[str, object]:
            return {"code": "0", "data": [spot_row]}

    client = OKXClient()
    monkeypatch.setattr("rivus.adapters.okx.client.requests.get", lambda *a, **k: _FakeResponse())
    bars = client._fetch_history_candles(
        "BTC-USDT", "okx_spot:BTC-USDT", "1Dutc", after_ms=1797206400000, limit=10
    )
    assert len(bars) == 1
    assert bars[0].volume == pytest.approx(2000.5)
    assert bars[0].base_volume == pytest.approx(2000.5)
    assert bars[0].quote_volume == pytest.approx(101025250)

    # Spot trade sizes and stored bar volumes pass through unchanged in base units.
    assert okx_trade_base_size("okx_spot:APT-USDT", Decimal("15.25")) == Decimal("15.25")
    volumes = np.array([1000000.5, 20000.25])
    converted = okx_base_unit_volumes(
        "okx_spot:APT-USDT",
        [
            dt.datetime(2023, 1, 1, tzinfo=dt.timezone.utc),
            dt.datetime(2023, 1, 2, tzinfo=dt.timezone.utc),
        ],
        volumes,
        frequency="1d",
        reference=VolumeReferenceColumns(),
    )
    assert_allclose(converted, volumes)


@pytest.mark.parametrize(
    ("frequency", "okx_bar", "step", "end"),
    [
        ("1d", "1Dutc", dt.timedelta(days=1), dt.datetime(2023, 1, 5, tzinfo=dt.timezone.utc)),
        ("1h", "1H", dt.timedelta(hours=1), dt.datetime(2023, 1, 1, 6, tzinfo=dt.timezone.utc)),
    ],
)
def test_bar_range_backfill_supports_okx_spot_1d_and_1h_and_records_coverage(
    monkeypatch: pytest.MonkeyPatch,
    frequency: str,
    okx_bar: str,
    step: dt.timedelta,
    end: dt.datetime,
) -> None:
    original = require_venue_descriptors()
    set_venue_descriptors(VenueDescriptorRegistry((OKX_DESCRIPTOR,), config_exchanges=("okx",)))
    try:
        monkeypatch.setattr(shards, "current_series_epoch", lambda _: 0)
        start = dt.datetime(2023, 1, 1, tzinfo=dt.timezone.utc)
        # APT-USDT is NOT in BASE_UNIT_CUTOVER_BY_SYMBOL: spot needs no contract cutover row.
        instrument_id = "okx_spot:APT-USDT"

        def fake_okx(url: str, params: dict[str, str]) -> tuple[int, Any]:
            assert params["instId"] == "APT-USDT"
            assert params["bar"] == okx_bar
            after_ms = int(params["after"])
            rows: list[list[str]] = []
            ts = end - step
            while ts >= start:
                ms = int(ts.timestamp() * 1000)
                if ms < after_ms:
                    rows.append(
                        [str(ms), "3.4", "3.6", "3.3", "3.5", "1000.5", "3501.75", "3501.75", "1"]
                    )
                ts -= step
            return 200, {"code": "0", "data": rows}

        store = _MemoryCasStore()
        recorded: list[BarCoverageRecord] = []
        request = RangeBackfillRequest(
            venue=bar_c.VENUE_OKX,
            instruments=(instrument_id,),
            frequency=frequency,
            start=start,
            end=end,
            mode=Mode.FILL_MISSING,
            dry_run=False,
            max_requests=20,
        )
        manifest = run(
            request,
            run_id=f"spot-{frequency}",
            ports=RunPorts(
                source=OkxHttpCandleSource(
                    http_get=fake_okx, sleep=lambda _: None, monotonic=lambda: 0.0, max_requests=20
                ),
                backend=cast(StorageBackend, store),
                claim=lambda *_: contextlib.nullcontext(True),
                clock=lambda: _NOW,
                record_coverage=recorded.append,
            ),
        )

        assert manifest.exit_code == ExitCode.OK
        assert len(manifest.months) == 1
        assert manifest.months[0].status is MonthStatus.WRITTEN
        assert manifest.months[0].holes_after == 0

        key = shard_key(instrument_id, frequency, "202301")
        frame = pd.read_feather(io.BytesIO(store.blobs[key]))
        expected_bars = int((end - start) / step)
        assert len(frame) == expected_bars
        assert_allclose(frame["volume"].to_numpy(), [1000.5] * expected_bars)
        assert_allclose(frame["base_volume"].to_numpy(), [1000.5] * expected_bars)
        assert_allclose(frame["quote_volume"].to_numpy(), [3501.75] * expected_bars)
        assert recorded == [
            BarCoverageRecord(
                instrument_id=instrument_id,
                frequency=frequency,
                start=start,
                end=end,
                vendor="okx",
                now=_NOW,
            )
        ]
    finally:
        set_venue_descriptors(original)


def test_bar_range_backfill_still_refuses_unknown_perp_without_cutover() -> None:
    request = RangeBackfillRequest(
        venue=bar_c.VENUE_OKX,
        instruments=("okx_perp:UNMEASURED-USDT-SWAP",),
        frequency="1h",
        start=dt.datetime(2023, 1, 1, tzinfo=dt.timezone.utc),
        end=dt.datetime(2023, 1, 2, tzinfo=dt.timezone.utc),
        mode=Mode.FILL_MISSING,
        dry_run=True,
        max_requests=10,
    )
    with pytest.raises(RequestError, match="BASE_UNIT_CUTOVER_BY_SYMBOL"):
        request.validate(now=_NOW)


def test_okx_bars_ingests_marked_crypto_spot_1h_and_1d_and_catalog_allows_spot_marks(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    assert AssetClass.CRYPTO_SPOT in OKX_BARS_COVERAGE.asset_classes
    original_rule = require_catalog_symbol_rule()
    set_catalog_symbol_rule(
        CatalogSymbolRule(
            prefixes=frozenset({"okx", "okx_perp", "binance_spot"}),
            alias=okx_catalog_symbol,
            resolvers_by_prefix={OKX_SPOT_PREFIX: okx_spot_canonical_symbol_from_tail},
        )
    )
    try:
        store = CatalogStore(LocalFileBackend(tmp_path))
        store.put_instrument(
            CanonicalInstrument(
                instrument_id="BTC-SPOT",
                asset_class=AssetClass.CRYPTO_SPOT,
                name="BTC/USDT spot",
                exchange="OKX",
                currency="USD",
                display_name="BTC/USDT spot",
                listing_date=dt.date(2021, 1, 29),
            )
        )
        mark = IngestMark(
            instrument_id="BTC-SPOT",
            frequencies=frozenset({IngestFrequency.HOUR_1, IngestFrequency.DAY_1}),
            marked_by="operator",
            marked_at=_NOW - dt.timedelta(days=1),
            reason="okx spot 33-pair onboarding",
        )
        assert store.check_ingest_mark(mark).asset_class is AssetClass.CRYPTO_SPOT

        seen: list[tuple[str, RangeBackfillRequest]] = []

        def fake_run(request: RangeBackfillRequest, *, run_id: str, ports: RunPorts) -> RunManifest:
            seen.append((run_id, request))
            return RunManifest(
                run_id=run_id,
                started_at=_NOW.isoformat(),
                instruments=[InstrumentReport(i, fetched_bars=4) for i in request.instruments],
                months=[],
                exit_code=ExitCode.OK,
            )

        monkeypatch.setattr("rivus.adapters.okx.market_data.bars_job.run_bar_range", fake_run)
        btc_spot = store.get_instrument("BTC-SPOT")
        assert btc_spot is not None
        snapshot = CatalogInstrumentSnapshot(
            lister=lambda ac: [btc_spot] if ac is AssetClass.CRYPTO_SPOT else [],
            mark_lister=lambda: [mark],
        )
        outcome = run_okx_bars(
            Mode.FILL_MISSING,
            IngestionRequest(("BTC-SPOT",), (dt.date(2026, 12, 1), dt.date(2026, 12, 3)), None),
            ports=OkxBarsPorts(
                source_factory=lambda: cast(Any, object()),
                backend=cast(Any, object()),
                claim=cast(Any, object()),
                snapshot=snapshot,
            ),
            context=OkxBarsRunContext(now=_NOW, dry_run=True, events=[]),
        )

        assert [(r.frequency, r.instruments) for _, r in seen] == [
            ("1h", ("okx_spot:BTC-USDT",)),
            ("1d", ("okx_spot:BTC-USDT",)),
        ]
        assert [run_id for run_id, _ in seen] == [
            f"okx_bars-{_NOW:%Y%m%dT%H%M%S}-BTC-SPOT",
            f"okx_bars-{_NOW:%Y%m%dT%H%M%S}-BTC-SPOT-1d",
        ]
        assert outcome.instruments_ingested == ("BTC-SPOT",)
        assert outcome.observations_written == 8
    finally:
        set_catalog_symbol_rule(original_rule)


def test_okx_spot_leg_never_incurs_perp_funding_in_cash_and_carry_book() -> None:
    original = require_venue_descriptors()
    set_venue_descriptors(VenueDescriptorRegistry((OKX_DESCRIPTOR,), config_exchanges=("okx",)))
    try:
        assert "okx_spot" in OKX_DESCRIPTOR.spot_instrument_prefixes
        assert "okx_spot" not in OKX_DESCRIPTOR.funded_perp_prefixes
        assert not is_funded_perp("okx_spot:BTC-USDT")
        assert is_funded_perp("okx_perp:BTC-USDT-SWAP")

        t0 = dt.datetime(2026, 1, 1, 0, 0, tzinfo=dt.timezone.utc)
        t1 = dt.datetime(2026, 1, 1, 8, 0, tzinfo=dt.timezone.utc)
        settlements = [FundingRate(timestamp=t1, rate=0.0005)]

        with pytest.raises(ValueError, match="non-funded instrument"):
            PerpFundingLedger({"okx_spot:BTC-USDT": [FundingRate(timestamp=t1, rate=0.0005)]})

        ledger = PerpFundingLedger({"okx_perp:BTC-USDT-SWAP": settlements})
        # Initial step sets charged_through; holding spot before first step is never funded.
        assert ledger.charge(
            t0,
            {"okx_spot:BTC-USDT": Decimal("2")},
            {"okx_spot:BTC-USDT": Decimal("50000")},
        ) == Decimal("0")

        # Cash-and-carry: long 2 BTC spot + short 2 BTC perp at $50,000, rate = +5 bps -> short perp
        # earns +$50.00, spot leg incurs exactly $0.00.
        pnl = ledger.charge(
            t1,
            {
                "okx_spot:BTC-USDT": Decimal("2"),
                "okx_perp:BTC-USDT-SWAP": Decimal("-2"),
            },
            {
                "okx_spot:BTC-USDT": Decimal("50000"),
                "okx_perp:BTC-USDT-SWAP": Decimal("50000"),
            },
        )
        assert pnl == Decimal("50.0000")
        summary = ledger.summary()
        assert summary.funding_pnl == Decimal("50.0000")
        assert summary.by_instrument == {"okx_perp:BTC-USDT-SWAP": Decimal("50.0000")}
        assert "okx_spot:BTC-USDT" not in summary.by_instrument
        assert summary.settlements_charged == 1
    finally:
        set_venue_descriptors(original)
