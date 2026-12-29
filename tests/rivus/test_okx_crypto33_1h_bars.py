"""Regression tests for the 16 newer crypto-33-1d OKX USDT perpetuals' 1h bar onboarding.

Covers contract-size / base-unit cutover table parity, ``-OKX`` alias resolution through
``bars_job`` / ``bar_range_backfill`` / ``volume_units``, and base-unit shard overlap & fill
behavior matching the empirically measured prod shards (2023-02..2024-12 stored in base units).
"""

from __future__ import annotations

import datetime as dt
import io
from decimal import Decimal
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose

from rivus.adapters.okx.bar_range_backfill import constant as bar_c
from rivus.adapters.okx.bar_range_backfill import shards
from rivus.adapters.okx.bar_range_backfill.candle import Candle, bare_symbol
from rivus.adapters.okx.bar_range_backfill.request import Mode, RangeBackfillRequest
from rivus.adapters.okx.bar_range_backfill.run import ExitCode
from rivus.adapters.okx.bar_range_backfill.types import RunPorts, ShardSpan
from rivus.adapters.okx.catalog_seed import okx_catalog_symbol
from rivus.adapters.okx.descriptor import OKX_DESCRIPTOR
from rivus.adapters.okx.market_data import bars_job as okx_bars_job
from rivus.adapters.okx.market_data.bars_job import (
    OkxBarsRunContext,
    instrument_id_for,
    run_okx_bars,
)
from rivus.adapters.okx.market_data.bars_ports import OkxBarsPorts
from rivus.adapters.okx.market_data.bars_source import VENUE_BARS_MARK_FREQUENCY
from rivus.adapters.okx.volume_units import (
    OKX_CONTRACT_SIZE_BY_SYMBOL,
    okx_base_unit_volumes,
    okx_trade_base_size,
)
from rivus.core.market_data.bars.timestamp_convention import stamped_feather_bytes
from rivus.core.market_data.bars.volume_units import VolumeReferenceColumns
from rivus.core.market_data.catalog.canonical import CanonicalInstrument
from rivus.core.market_data.catalog.ingest_mark import IngestMark
from rivus.core.market_data.catalog.schema import AssetClass
from rivus.core.market_data.constant import (
    BASE_UNIT_CUTOVER_BY_SYMBOL,
    BASE_UNIT_FROM_INCEPTION_BAR,
)
from rivus.core.market_data.fields.ingestion.coverage import CatalogInstrumentSnapshot
from rivus.core.market_data.fields.ingestion.source_manifest import IngestionRequest

_NOW = dt.datetime(2026, 12, 13, 12, 0, tzinfo=dt.timezone.utc)

_CRYPTO33_NEW_CTVAL: dict[str, float] = {
    "1INCH": 1.0,
    "AGLD": 1.0,
    "ALGO": 10.0,
    "APE": 0.1,
    "API3": 1.0,
    "APT": 1.0,
    "AXS": 0.1,
    "BAND": 1.0,
    "BAT": 10.0,
    "BICO": 1.0,
    "CELO": 1.0,
    "CFX": 10.0,
    "CHZ": 10.0,
    "CRO": 10.0,
    "CRV": 1.0,
    "DYDX": 1.0,
}

_CANONICAL_BY_BARE: dict[str, str] = {
    coin: (f"{coin}-OKX" if coin in ("APT", "AXS", "BAND") else coin)
    for coin in _CRYPTO33_NEW_CTVAL
}


def test_crypto33_new_perps_have_matching_ctval_and_inception_base_unit_cutover() -> None:
    assert set(OKX_CONTRACT_SIZE_BY_SYMBOL) == set(BASE_UNIT_CUTOVER_BY_SYMBOL)
    assert set(_CRYPTO33_NEW_CTVAL) <= OKX_DESCRIPTOR.contract_size_symbols
    for coin, expected_ctval in _CRYPTO33_NEW_CTVAL.items():
        assert OKX_CONTRACT_SIZE_BY_SYMBOL[coin] == expected_ctval
        assert BASE_UNIT_CUTOVER_BY_SYMBOL[coin] == BASE_UNIT_FROM_INCEPTION_BAR
        assert okx_trade_base_size(f"okx_perp:{coin}-USDT-SWAP", Decimal("15")) == Decimal(
            "15"
        ) * Decimal(str(expected_ctval))


def test_crypto33_canonical_aliases_resolve_through_catalog_bars_job_and_backfill(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for coin, expected_canonical in _CANONICAL_BY_BARE.items():
        assert okx_catalog_symbol(coin) == expected_canonical
        fetch_id = instrument_id_for(expected_canonical)
        assert fetch_id == f"okx_perp:{coin}-USDT-SWAP"
        assert bare_symbol(fetch_id) == coin
        RangeBackfillRequest(
            venue=bar_c.VENUE_OKX,
            instruments=(fetch_id,),
            frequency="1h",
            start=dt.datetime(2024, 12, 31, tzinfo=dt.timezone.utc),
            end=dt.datetime(2026, 12, 12, tzinfo=dt.timezone.utc),
            mode=Mode.FILL_MISSING,
            dry_run=True,
            max_requests=200,
        ).validate(now=_NOW)

    canonical_ids = tuple(_CANONICAL_BY_BARE.values())
    rows = [
        CanonicalInstrument(
            instrument_id=sym,
            asset_class=AssetClass.CRYPTO_PERP,
            name=sym,
            exchange="OKX",
            currency="USD",
            display_name=sym,
            listing_date=dt.date(2022, 10, 19),
        )
        for sym in canonical_ids
    ]
    marks = [
        IngestMark(
            instrument_id=sym,
            frequencies=frozenset({VENUE_BARS_MARK_FREQUENCY}),
            marked_by="operator",
            marked_at=_NOW - dt.timedelta(days=1),
            reason="test-skip",
        )
        for sym in canonical_ids
    ]
    snapshot = CatalogInstrumentSnapshot(
        lister=lambda asset_class: [r for r in rows if r.asset_class is asset_class],
        mark_lister=lambda: marks,
    )
    seen: list[RangeBackfillRequest] = []

    def fake_run(request: RangeBackfillRequest, *, run_id: str, ports: RunPorts) -> object:
        seen.append(request)
        return SimpleNamespace(months=[], exit_code=ExitCode.OK, instruments=[])

    monkeypatch.setattr(okx_bars_job, "run_bar_range", fake_run)
    events: list[dict[str, object]] = []
    outcome = run_okx_bars(
        Mode.FILL_MISSING,
        IngestionRequest(
            canonical_ids,
            (dt.date(2025, 1, 1), dt.date(2025, 1, 31)),
            None,
        ),
        ports=OkxBarsPorts(
            source_factory=lambda: cast(Any, object()),
            backend=cast(Any, object()),
            claim=cast(Any, object()),
            snapshot=snapshot,
        ),
        context=OkxBarsRunContext(now=_NOW, dry_run=True, events=events),
    )

    assert len(seen) == 1
    assert seen[0].instruments == tuple(f"okx_perp:{c}-USDT-SWAP" for c in _CRYPTO33_NEW_CTVAL)
    assert outcome.instruments_ingested == canonical_ids
    assert events == []


@pytest.mark.parametrize(
    ("coin", "ct_val", "stored_base_vol", "close"),
    [
        ("ALGO", 10.0, 3_000_000.0, 0.3429),
        ("APE", 0.1, 300_000.0, 1.2334),
        ("AXS", 0.1, 12_450.5, 6.20),
        ("BAT", 10.0, 480_000.0, 0.251),
        ("CFX", 10.0, 1_950_000.0, 0.162),
        ("CHZ", 10.0, 4_200_000.0, 0.088),
        ("CRO", 10.0, 2_100_000.0, 0.145),
    ],
)
def test_okx_base_unit_volumes_preserves_base_stored_2023_2024_shards_without_rescaling(
    coin: str, ct_val: float, stored_base_vol: float, close: float
) -> None:
    assert OKX_CONTRACT_SIZE_BY_SYMBOL[coin] == ct_val
    timestamps = [
        dt.datetime(2023, 2, 28, 19, tzinfo=dt.timezone.utc),
        dt.datetime(2024, 12, 31, 18, tzinfo=dt.timezone.utc),
    ]
    volumes = np.array([stored_base_vol, stored_base_vol * 0.5], dtype=np.float64)
    # Even without base_volume, inception cutover prevents multiplying base units by ctVal.
    out = okx_base_unit_volumes(
        f"okx_perp:{coin}-USDT-SWAP",
        timestamps,
        volumes,
        frequency="1h",
        reference=VolumeReferenceColumns(
            closes=np.array([close, close], dtype=np.float64),
            quote_volumes=volumes * close,
        ),
    )
    assert_allclose(out, volumes)


@pytest.mark.parametrize(
    ("coin", "contracts", "base_vol"),
    [("ALGO", 300_000.0, 3_000_000.0), ("AXS", 124_505.0, 12_450.5)],
)
def test_fill_missing_and_join_columns_verify_base_units_on_202412_seam_and_new_202501_shard(
    monkeypatch: pytest.MonkeyPatch, coin: str, contracts: float, base_vol: float
) -> None:
    monkeypatch.setattr(shards, "current_series_epoch", lambda _: 0)
    instrument_id = f"okx_perp:{coin}-USDT-SWAP"

    # Existing 2024-12 seam: hours 20..22 present in base units, hour 23 missing (matches prod).
    seam_start = dt.datetime(2024, 12, 31, 20, tzinfo=dt.timezone.utc)
    seam_candles = [
        Candle(
            ts=seam_start + dt.timedelta(hours=i),
            open=1.0,
            high=1.1,
            low=0.9,
            close=1.05,
            volume=contracts + i,
            base_volume=base_vol + i * OKX_CONTRACT_SIZE_BY_SYMBOL[coin],
            quote_volume=(base_vol + i * OKX_CONTRACT_SIZE_BY_SYMBOL[coin]) * 1.05,
        )
        for i in range(4)
    ]
    existing_base = stamped_feather_bytes(
        pd.DataFrame(
            [
                {
                    "timestamp": cd.ts,
                    "open": cd.open,
                    "high": cd.high,
                    "low": cd.low,
                    "close": cd.close,
                    "volume": cd.base_volume,
                    "quote_volume": cd.quote_volume,
                    "base_volume": cd.base_volume,
                    "instrument_id": instrument_id,
                }
                for cd in seam_candles[:3]
            ]
        ),
        epoch=0,
    )
    seam_span = ShardSpan(
        "202412",
        instrument_id,
        seam_start,
        seam_start + dt.timedelta(hours=4),
        "1h",
    )
    edit = shards.fill_missing(existing_base, seam_candles, seam_span)
    assert edit.rows_added == 1
    assert edit.holes_after == 0
    after = pd.read_feather(io.BytesIO(cast(bytes, edit.new_bytes))).set_index("timestamp")
    assert_allclose(after.at[seam_candles[3].ts, "volume"], seam_candles[3].base_volume)
    assert_allclose(after.at[seam_candles[3].ts, "base_volume"], seam_candles[3].base_volume)

    # A contract-unit stored shard must abort with unit_mismatch (zero silent unit mixing).
    existing_contracts = stamped_feather_bytes(
        pd.DataFrame(
            [
                {
                    "timestamp": cd.ts,
                    "open": cd.open,
                    "high": cd.high,
                    "low": cd.low,
                    "close": cd.close,
                    "volume": cd.volume,
                    "instrument_id": instrument_id,
                }
                for cd in seam_candles[:3]
            ]
        ),
        epoch=0,
    )
    with pytest.raises(shards.ShardAbortError) as abort:
        shards.fill_missing(existing_contracts, seam_candles, seam_span)
    assert abort.value.reason == bar_c.UNIT_MISMATCH_REASON

    # Absent new 2025-01 shard writes base units (idx 6), not contracts (idx 5).
    jan_start = dt.datetime(2025, 1, 1, 0, tzinfo=dt.timezone.utc)
    jan_candles = [
        Candle(
            ts=jan_start + dt.timedelta(hours=i),
            open=1.0,
            high=1.1,
            low=0.9,
            close=1.05,
            volume=contracts,
            base_volume=base_vol,
            quote_volume=base_vol * 1.05,
        )
        for i in range(3)
    ]
    jan_edit = shards.fill_missing(
        None,
        jan_candles,
        ShardSpan("202501", instrument_id, jan_start, jan_start + dt.timedelta(hours=3), "1h"),
    )
    assert jan_edit.rows_added == 3
    assert jan_edit.holes_after == 0
    jan_frame = pd.read_feather(io.BytesIO(cast(bytes, jan_edit.new_bytes)))
    assert_allclose(jan_frame["volume"].to_numpy(), [base_vol] * 3)
    assert_allclose(jan_frame["base_volume"].to_numpy(), [base_vol] * 3)

    # join_columns on a base-unit shard with null quote/base fills cleanly without unit_mismatch.
    null_cols = stamped_feather_bytes(
        pd.DataFrame(
            [
                {
                    "timestamp": cd.ts,
                    "open": cd.open,
                    "high": cd.high,
                    "low": cd.low,
                    "close": cd.close,
                    "volume": cd.base_volume,
                    "quote_volume": np.nan,
                    "base_volume": np.nan,
                    "instrument_id": instrument_id,
                }
                for cd in seam_candles[:3]
            ]
        ),
        epoch=0,
    )
    joined = shards.join_columns(null_cols, seam_candles[:3], seam_span)
    assert joined.columns_set == {"quote_volume": 3, "base_volume": 3}
    joined_frame = pd.read_feather(io.BytesIO(cast(bytes, joined.new_bytes)))
    assert_allclose(
        joined_frame["base_volume"].to_numpy(),
        [cd.base_volume for cd in seam_candles[:3]],
    )


_TIER2_HYPERLIQUID_OVERLAP_CTVAL: dict[str, float] = {
    "ARB": 10.0,
    "OP": 1.0,
    "WIF": 1.0,
}


def test_tier2_arb_op_wif_ctval_cutover_trade_size_and_backfill_requests() -> None:
    assert set(OKX_CONTRACT_SIZE_BY_SYMBOL) == set(BASE_UNIT_CUTOVER_BY_SYMBOL)
    assert set(_TIER2_HYPERLIQUID_OVERLAP_CTVAL) <= OKX_DESCRIPTOR.contract_size_symbols
    for coin, expected_ctval in _TIER2_HYPERLIQUID_OVERLAP_CTVAL.items():
        assert OKX_CONTRACT_SIZE_BY_SYMBOL[coin] == expected_ctval
        assert BASE_UNIT_CUTOVER_BY_SYMBOL[coin] == BASE_UNIT_FROM_INCEPTION_BAR
        assert okx_catalog_symbol(coin) == coin
        fetch_id = instrument_id_for(coin)
        assert fetch_id == f"okx_perp:{coin}-USDT-SWAP"
        assert bare_symbol(fetch_id) == coin
        assert okx_trade_base_size(fetch_id, Decimal("15")) == Decimal("15") * Decimal(
            str(expected_ctval)
        )
        for frequency in ("1d", "1h"):
            RangeBackfillRequest(
                venue=bar_c.VENUE_OKX,
                instruments=(fetch_id,),
                frequency=frequency,
                start=dt.datetime(2023, 3, 24, tzinfo=dt.timezone.utc),
                end=dt.datetime(2026, 12, 12, tzinfo=dt.timezone.utc),
                mode=Mode.FILL_MISSING,
                dry_run=True,
                max_requests=200,
            ).validate(now=_NOW)


@pytest.mark.parametrize(
    ("coin", "stored_base_vol", "close"),
    [
        ("ARB", 6_000_000.0, 1.159),
        ("OP", 5_000_000.0, 1.379),
        ("WIF", 1_900_000.0, 2.475),
    ],
)
@pytest.mark.parametrize("frequency", ["1h", "1d"])
def test_tier2_arb_op_wif_base_unit_volumes_preserve_stored_bars_without_rescaling(
    coin: str, stored_base_vol: float, close: float, frequency: str
) -> None:
    timestamps = [
        dt.datetime(2023, 6, 1, 0, tzinfo=dt.timezone.utc),
        dt.datetime(2024, 6, 30, 0, tzinfo=dt.timezone.utc),
    ]
    volumes = np.array([stored_base_vol, stored_base_vol * 0.5], dtype=np.float64)
    out = okx_base_unit_volumes(
        f"okx_perp:{coin}-USDT-SWAP",
        timestamps,
        volumes,
        frequency=frequency,
        reference=VolumeReferenceColumns(
            closes=np.array([close, close], dtype=np.float64),
            quote_volumes=volumes * close,
        ),
    )
    assert_allclose(out, volumes)


def test_tier2_arb_fill_missing_writes_1d_in_base_units_and_refuses_contract_shard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(shards, "current_series_epoch", lambda _: 0)
    instrument_id = "okx_perp:ARB-USDT-SWAP"
    day_start = dt.datetime(2023, 3, 24, 0, tzinfo=dt.timezone.utc)
    day_candles = [
        Candle(
            ts=day_start + dt.timedelta(days=i),
            open=1.2,
            high=1.3,
            low=1.1,
            close=1.25,
            volume=40_000_000.0 + i,
            base_volume=(40_000_000.0 + i) * 10.0,
            quote_volume=(40_000_000.0 + i) * 10.0 * 1.25,
        )
        for i in range(3)
    ]
    day_edit = shards.fill_missing(
        None,
        day_candles,
        ShardSpan("202303", instrument_id, day_start, day_start + dt.timedelta(days=3), "1d"),
    )
    assert day_edit.rows_added == 3
    day_frame = pd.read_feather(io.BytesIO(cast(bytes, day_edit.new_bytes)))
    assert_allclose(day_frame["volume"].to_numpy(), [cd.base_volume for cd in day_candles])
    assert_allclose(day_frame["base_volume"].to_numpy(), [cd.base_volume for cd in day_candles])

    seam_start = dt.datetime(2024, 6, 30, 20, tzinfo=dt.timezone.utc)
    seam_candles = [
        Candle(
            ts=seam_start + dt.timedelta(hours=i),
            open=0.8,
            high=0.82,
            low=0.79,
            close=0.81,
            volume=90_000.0 + i,
            base_volume=(90_000.0 + i) * 10.0,
            quote_volume=(90_000.0 + i) * 10.0 * 0.81,
        )
        for i in range(4)
    ]
    contract_shard = stamped_feather_bytes(
        pd.DataFrame(
            [
                {
                    "timestamp": cd.ts,
                    "open": cd.open,
                    "high": cd.high,
                    "low": cd.low,
                    "close": cd.close,
                    "volume": cd.volume,
                    "instrument_id": instrument_id,
                }
                for cd in seam_candles[:3]
            ]
        ),
        epoch=0,
    )
    with pytest.raises(shards.ShardAbortError) as abort:
        shards.fill_missing(
            contract_shard,
            seam_candles,
            ShardSpan(
                "202406",
                instrument_id,
                seam_start,
                seam_start + dt.timedelta(hours=4),
                "1h",
            ),
        )
    assert abort.value.reason == bar_c.UNIT_MISMATCH_REASON
