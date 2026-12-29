"""Contract tests for the daily catalog sync domain planner and authority parsers."""

from __future__ import annotations

import datetime as dt
import io
from collections.abc import Callable, Mapping
from typing import cast

import pandas as pd
import pytest
import requests
from defusedxml import DefusedXmlException

from rivus.adapters.local.catalog_sync_sources import (
    SZSE_REPORT_URL,
    CryptoVenueId,
    USEquityAuthorityCredentials,
    _DetailEnrichmentContext,
    _enrich_missing_us_listing_dates,
    _fetch_polygon_active_tickers,
    _fetch_polygon_inactive_delisted_date,
    _fetch_polygon_ticker_detail_list_date,
    _fetch_sse_delisted,
    _fetch_sse_listing_dates,
    _fetch_szse_authority_tables,
    _make_polygon_pacer,
    _PolygonRequestPacer,
    fetch_ashare_authority_snapshot,
    fetch_us_equity_authority_snapshot,
    parse_alpaca_assets_payload,
    parse_gate_futures_payload,
    parse_hyperliquid_meta_payload,
    parse_lighter_order_books_payload,
    parse_nasdaq_listed_text,
    parse_nasdaq_trade_halts_rss,
    parse_okx_instruments_payload,
    parse_other_listed_text,
    parse_polygon_tickers_payload,
    parse_tencent_quote_is_halted_or_zero_vol,
    parse_tiingo_supported_tickers_csv,
    parse_tiingo_supported_tickers_dates,
    parse_tushare_szse_stock_basic,
)
from rivus.adapters.okx.catalog_seed import (
    load_okx_commodity_seed,
    load_okx_tokenized_equity_seed,
    okx_catalog_symbol,
)
from rivus.adapters.okx.constant import (
    OKX_INST_CATEGORY_COMMODITY,
    OKX_INST_CATEGORY_CRYPTO,
    OKX_INST_CATEGORY_EQUITY,
)
from rivus.adapters.okx.volume_units import OKX_CONTRACT_SIZE_BY_SYMBOL
from rivus.adapters.tushare.client import StockBasicRecord, TushareSource
from rivus.core.market_data.catalog.canonical import CanonicalInstrument
from rivus.core.market_data.catalog.daily_sync import (
    AShareAuthoritySnapshot,
    AShareCsiConstituent,
    AShareDelistingEvidence,
    CatalogSyncAnomalyKind,
    CatalogSyncOptions,
    CircuitBreakerThresholds,
    CryptoAuthoritySnapshot,
    CryptoNewSwapCandidate,
    CryptoRetirementEvidence,
    DailySyncInputs,
    USEquityAuthoritySnapshot,
    USEquityDirectoryEntry,
    USEquityReferenceTicker,
    apply_monotonic_delisting_guard,
    plan_daily_catalog_sync,
)
from rivus.core.market_data.catalog.delisting_refresh import (
    BrokerAssetStatus,
    DelistingEvidence,
    previous_weekday,
)
from rivus.core.market_data.catalog.schema import AssetClass
from rivus.core.market_data.constant import BASE_UNIT_CUTOVER_BY_SYMBOL

_AS_OF = dt.date(2026, 12, 14)


def _us_inst(
    instrument_id: str,
    *,
    listing_date: dt.date | None = dt.date(2020, 1, 2),
    delisting_date: dt.date | None = None,
    exchange: str = "Q",
) -> CanonicalInstrument:
    return CanonicalInstrument(
        instrument_id=instrument_id,
        asset_class=AssetClass.US_EQUITY,
        name=f"{instrument_id} Corp",
        exchange=exchange,
        currency="USD",
        display_name=f"{instrument_id} Corp",
        listing_date=listing_date,
        delisting_date=delisting_date,
    )


def _crypto_inst(
    instrument_id: str,
    *,
    exchange: str,
    asset_class: AssetClass = AssetClass.CRYPTO_PERP,
    listing_date: dt.date = dt.date(2023, 1, 1),
    delisting_date: dt.date | None = None,
) -> CanonicalInstrument:
    return CanonicalInstrument(
        instrument_id=instrument_id,
        asset_class=asset_class,
        name=instrument_id,
        exchange=exchange,
        currency="USD",
        display_name=instrument_id,
        listing_date=listing_date,
        delisting_date=delisting_date,
    )


def _ashare_inst(
    symbol: str,
    *,
    exchange: str = "SH",
    listing_date: dt.date = dt.date(2015, 6, 1),
    delisting_date: dt.date | None = None,
) -> CanonicalInstrument:
    return CanonicalInstrument(
        instrument_id=symbol,
        asset_class=AssetClass.A_SHARE,
        name=f"AShare {symbol}",
        exchange=exchange,
        currency="CNY",
        display_name=f"AShare {symbol}",
        listing_date=listing_date,
        delisting_date=delisting_date,
    )


def _off_directory(
    *, reference_delisted: dt.date | None, reference_active: bool
) -> DelistingEvidence:
    return DelistingEvidence(
        in_exchange_directory=False,
        broker_status=BrokerAssetStatus.ACTIVE,
        broker_tradable=True,
        reference_delisted_date=reference_delisted,
        reference_active=reference_active,
        eod_last_bar_date=None,
    )


@pytest.mark.parametrize(
    ("gone", "evidence", "successor"),
    [
        # 2026-12-23: CSTE suspended; reference and broker still listed it.
        ("CSTE", _off_directory(reference_delisted=None, reference_active=True), None),
        # 2026-12-22: BOLD became AATD.
        ("BOLD", _off_directory(reference_delisted=None, reference_active=True), "AATD"),
    ],
    ids=["suspension", "rename"],
)
def test_replay_name_off_the_exchange_directory_is_retired_the_same_day(
    gone: str, evidence: DelistingEvidence, successor: str | None
) -> None:
    listed = ["AAPL", *([successor] if successor else [])]
    snapshot = USEquityAuthoritySnapshot(
        directory={t: USEquityDirectoryEntry(t, t, "Q", False, False) for t in listed},
        active_reference={
            t: USEquityReferenceTicker(t, t, "XNAS", "CS", True, dt.date(2026, 12, 14))
            for t in listed
        },
        delisting_evidence={gone: evidence},
    )

    plan = plan_daily_catalog_sync(
        [_us_inst("AAPL"), _us_inst(gone)], DailySyncInputs(us_equity=snapshot), as_of=_AS_OF
    )

    assert [(r.instrument_id, r.delisting_date) for r in plan.retirements] == [
        (gone, previous_weekday(_AS_OF))
    ]
    assert [a.instrument_id for a in plan.additions] == ([successor] if successor else [])


@pytest.mark.parametrize("parse", [parse_nasdaq_listed_text, parse_other_listed_text])
def test_a_cut_off_symbol_directory_is_refused(parse: Callable[[str], object]) -> None:
    with pytest.raises(ValueError, match="File Creation Time"):
        parse("Symbol|ACT Symbol|Security Name\nAAPL|AAPL|Apple Inc.\n")


def test_us_equity_additions_junk_filter_eq_collision_and_etf_allowlist() -> None:
    existing = [_crypto_inst("SOL", exchange="OKX")]
    directory = {
        "NEWIPO": USEquityDirectoryEntry("NEWIPO", "New IPO Inc.", "Q", False, False),
        "ADRCO": USEquityDirectoryEntry("ADRCO", "Global ADR Co.", "N", False, False),
        "ATOM": USEquityDirectoryEntry("ATOM", "Atomera Inc.", "Q", False, False),
        "SOL": USEquityDirectoryEntry("SOL", "Emeren Group Ltd", "N", False, False),
        "VOO": USEquityDirectoryEntry("VOO", "Vanguard S&P 500 ETF", "P", True, False),
        "NICHE": USEquityDirectoryEntry("NICHE", "Niche 3x Leveraged ETF", "P", True, False),
        "JNKW": USEquityDirectoryEntry("JNKW", "Junk Corp Warrant", "Q", False, False),
        "PREF-P": USEquityDirectoryEntry("PREF-P", "Bank Preferred Shares", "N", False, False),
        "DEBT": USEquityDirectoryEntry(
            "DEBT", "Acme 7.50% Senior Notes Due 2031", "N", False, False
        ),
        "ZTEST": USEquityDirectoryEntry("ZTEST", "Nasdaq Test Issue", "Q", False, True),
    }
    active_ref = {
        "NEWIPO": USEquityReferenceTicker(
            "NEWIPO", "New IPO Inc.", "XNAS", "CS", True, dt.date(2026, 12, 10)
        ),
        "ADRCO": USEquityReferenceTicker(
            "ADRCO", "Global ADR Co.", "XNYS", "ADRC", True, dt.date(2026, 12, 11)
        ),
        "ATOM": USEquityReferenceTicker(
            "ATOM", "Atomera Inc.", "XNAS", "CS", True, dt.date(2016, 8, 5)
        ),
        "SOL": USEquityReferenceTicker(
            "SOL", "Emeren Group Ltd", "XNYS", "CS", True, dt.date(2008, 1, 29)
        ),
        "VOO": USEquityReferenceTicker(
            "VOO", "Vanguard S&P 500 ETF", "ARCX", "ETF", True, dt.date(2010, 9, 9)
        ),
        "NICHE": USEquityReferenceTicker(
            "NICHE", "Niche 3x Leveraged ETF", "ARCX", "ETF", True, dt.date(2025, 1, 2)
        ),
        "JNKW": USEquityReferenceTicker(
            "JNKW", "Junk Corp Warrant", "XNAS", "CS", True, dt.date(2026, 12, 1)
        ),
        "PREF-P": USEquityReferenceTicker(
            "PREF-P", "Bank Preferred Shares", "XNYS", "CS", True, dt.date(2026, 12, 1)
        ),
        "DEBT": USEquityReferenceTicker(
            "DEBT", "Acme 7.50% Senior Notes Due 2031", "XNYS", "CS", True, dt.date(2026, 12, 1)
        ),
        "ZTEST": USEquityReferenceTicker(
            "ZTEST", "Nasdaq Test Issue", "XNAS", "CS", True, dt.date(2026, 12, 1)
        ),
    }
    snapshot = USEquityAuthoritySnapshot(
        directory=directory,
        active_reference=active_ref,
        delisting_evidence={},
    )

    plan = plan_daily_catalog_sync(
        existing,
        DailySyncInputs(us_equity=snapshot),
        as_of=_AS_OF,
        options=CatalogSyncOptions(allowlisted_etfs=frozenset({"VOO"})),
    )

    assert not plan.circuit_breaker_tripped
    added_by_id = {a.instrument_id: a for a in plan.additions}
    assert set(added_by_id) == {"NEWIPO", "ADRCO", "ATOM-EQ", "VOO"}
    assert "SOL-EQ" not in added_by_id
    assert added_by_id["ATOM-EQ"].fetch_symbol == "ATOM"
    assert added_by_id["NEWIPO"].exchange == "Q"
    assert added_by_id["ADRCO"].exchange == "N"
    assert added_by_id["VOO"].exchange == "P"
    assert any(
        a.kind is CatalogSyncAnomalyKind.SYMBOL_CONFLICT and a.symbol == "SOL"
        for a in plan.anomalies
    )


def test_reused_ticker_never_auto_cleared_and_emits_anomaly() -> None:
    existing = [_us_inst("REUSED", delisting_date=dt.date(2024, 6, 1))]
    snapshot = USEquityAuthoritySnapshot(
        directory={"REUSED": USEquityDirectoryEntry("REUSED", "New Co Inc.", "Q", False, False)},
        active_reference={
            "REUSED": USEquityReferenceTicker(
                "REUSED", "New Co Inc.", "XNAS", "CS", True, dt.date(2026, 11, 1)
            )
        },
        delisting_evidence={},
        open_halts={},
    )

    plan = plan_daily_catalog_sync(existing, DailySyncInputs(us_equity=snapshot), as_of=_AS_OF)

    assert not plan.additions
    assert not plan.retirements
    assert len(plan.anomalies) == 1
    assert plan.anomalies[0].kind is CatalogSyncAnomalyKind.REUSED_TICKER_DETECTED
    assert plan.anomalies[0].symbol == "REUSED"


def test_crypto_two_signal_retirements_and_unwired_okx_swap_safety_guard() -> None:
    existing = [
        _crypto_inst("DEADOKX", exchange="OKX"),
        _crypto_inst("FLAKYOKX", exchange="OKX"),
        _crypto_inst("DEADHL-HL", exchange="HYPERLIQUID"),
        _crypto_inst("DEADGATE-GATE", exchange="GATE"),
        _crypto_inst("DEADLTR-LIGHTER", exchange="LIGHTER"),
    ]
    snapshot = CryptoAuthoritySnapshot(
        authority_row_counts={
            CryptoVenueId.OKX.value: 150,
            CryptoVenueId.HYPERLIQUID.value: 200,
            CryptoVenueId.GATE.value: 400,
            CryptoVenueId.LIGHTER.value: 90,
        },
        retirement_evidence=(
            CryptoRetirementEvidence(
                instrument_id="DEADOKX",
                venue=CryptoVenueId.OKX.value,
                asset_class=AssetClass.CRYPTO_PERP,
                venue_primary_delisted=True,
                venue_secondary_confirmed=True,
                delisting_date=_AS_OF,
                detail="absent + 51001",
            ),
            CryptoRetirementEvidence(
                instrument_id="FLAKYOKX",
                venue=CryptoVenueId.OKX.value,
                asset_class=AssetClass.CRYPTO_PERP,
                venue_primary_delisted=True,
                venue_secondary_confirmed=False,
                delisting_date=_AS_OF,
                detail="absent without 51001",
            ),
            CryptoRetirementEvidence(
                instrument_id="DEADHL-HL",
                venue=CryptoVenueId.HYPERLIQUID.value,
                asset_class=AssetClass.CRYPTO_PERP,
                venue_primary_delisted=True,
                venue_secondary_confirmed=True,
                delisting_date=_AS_OF,
                detail="isDelisted=true",
            ),
            CryptoRetirementEvidence(
                instrument_id="DEADGATE-GATE",
                venue=CryptoVenueId.GATE.value,
                asset_class=AssetClass.CRYPTO_PERP,
                venue_primary_delisted=True,
                venue_secondary_confirmed=True,
                delisting_date=_AS_OF,
                detail="in_delisting=true",
            ),
            CryptoRetirementEvidence(
                instrument_id="DEADLTR-LIGHTER",
                venue=CryptoVenueId.LIGHTER.value,
                asset_class=AssetClass.CRYPTO_PERP,
                venue_primary_delisted=True,
                venue_secondary_confirmed=True,
                delisting_date=_AS_OF,
                detail="status=inactive",
            ),
        ),
        live_crypto_swaps=(
            CryptoNewSwapCandidate(
                "WIREDNEW", "WIREDNEW-USDT-SWAP", CryptoVenueId.OKX.value, dt.date(2026, 12, 1), 1.0
            ),
            CryptoNewSwapCandidate(
                "UNWIREDX",
                "UNWIREDX-USDT-SWAP",
                CryptoVenueId.OKX.value,
                dt.date(2026, 12, 1),
                10.0,
            ),
        ),
    )

    plan = plan_daily_catalog_sync(
        existing,
        DailySyncInputs(crypto=snapshot),
        as_of=_AS_OF,
        options=CatalogSyncOptions(wired_crypto_swap_symbols=frozenset({"WIREDNEW"})),
    )

    assert not plan.circuit_breaker_tripped
    assert {r.instrument_id for r in plan.retirements} == {
        "DEADOKX",
        "DEADHL-HL",
        "DEADGATE-GATE",
        "DEADLTR-LIGHTER",
    }
    assert [a.instrument_id for a in plan.additions] == ["WIREDNEW"]
    assert any(
        a.kind is CatalogSyncAnomalyKind.UNWIRED_CRYPTO_SWAP and a.symbol == "UNWIREDX"
        for a in plan.anomalies
    )
    assert any(
        a.kind is CatalogSyncAnomalyKind.UNCORROBORATED_DELISTING and a.symbol == "FLAKYOKX"
        for a in plan.anomalies
    )


def test_ashare_corroborated_delisting_and_csi300_preserves_exited_constituents() -> None:
    existing = [
        _ashare_inst("601059"),
        _ashare_inst("600000"),
        _ashare_inst("000001", exchange="SZ"),
    ]
    snapshot = AShareAuthoritySnapshot(
        csi300_constituents=(
            AShareCsiConstituent("600000", "600000.SH", "Pudong Dev", "SH", dt.date(1999, 11, 10)),
            AShareCsiConstituent("002294", "002294.SZ", "Salubris", "SZ", dt.date(2009, 9, 10)),
            AShareCsiConstituent("300999", "300999.SZ", "NoDateCo", "SZ", None),
        ),
        delisting_evidence=(
            AShareDelistingEvidence(
                symbol="601059",
                in_exchange_delisted_list=True,
                halted_or_zero_vol_quote=True,
                delisting_date=dt.date(2026, 10, 19),
                detail="SSE delisted + zero-vol quote",
            ),
            AShareDelistingEvidence(
                symbol="000001",
                in_exchange_delisted_list=True,
                halted_or_zero_vol_quote=False,
                delisting_date=dt.date(2026, 12, 10),
                detail="still trading quote",
            ),
        ),
        exchange_directory_count=5100,
    )

    plan = plan_daily_catalog_sync(existing, DailySyncInputs(a_share=snapshot), as_of=_AS_OF)

    assert not plan.circuit_breaker_tripped
    assert [(r.instrument_id, r.delisting_date) for r in plan.retirements] == [
        ("601059", dt.date(2026, 10, 19))
    ]
    assert [(a.instrument_id, a.fetch_symbol, a.listing_date) for a in plan.additions] == [
        ("002294", "002294.SZ", dt.date(2009, 9, 10))
    ]
    assert any(
        a.kind is CatalogSyncAnomalyKind.MISSING_LISTING_DATE and a.symbol == "300999"
        for a in plan.anomalies
    )
    assert any(
        a.kind is CatalogSyncAnomalyKind.UNCORROBORATED_DELISTING and a.symbol == "000001"
        for a in plan.anomalies
    )


def test_circuit_breakers_trip_on_empty_authority_and_thresholds() -> None:
    empty_plan = plan_daily_catalog_sync(
        [],
        DailySyncInputs(
            us_equity=USEquityAuthoritySnapshot(
                directory={}, active_reference={}, delisting_evidence={}
            ),
            crypto=CryptoAuthoritySnapshot(
                authority_row_counts={CryptoVenueId.OKX.value: 0},
                retirement_evidence=(),
                live_crypto_swaps=(),
            ),
            a_share=AShareAuthoritySnapshot(
                csi300_constituents=(),
                delisting_evidence=(),
                exchange_directory_count=0,
            ),
        ),
        as_of=_AS_OF,
    )
    assert empty_plan.circuit_breaker_tripped
    assert len(empty_plan.circuit_breaker_reasons) == 5

    existing = [_us_inst(f"T{i}") for i in range(3)]
    delist_ev = {
        f"T{i}": DelistingEvidence(
            in_exchange_directory=False,
            broker_status=BrokerAssetStatus.INACTIVE,
            broker_tradable=False,
            reference_delisted_date=dt.date(2026, 12, 10),
            reference_active=False,
            eod_last_bar_date=dt.date(2026, 12, 9),
        )
        for i in range(3)
    }
    threshold_plan = plan_daily_catalog_sync(
        existing,
        DailySyncInputs(
            us_equity=USEquityAuthoritySnapshot(
                directory={"AAPL": USEquityDirectoryEntry("AAPL", "Apple", "Q", False, False)},
                active_reference={
                    "AAPL": USEquityReferenceTicker(
                        "AAPL", "Apple", "XNAS", "CS", True, dt.date(1980, 12, 12)
                    )
                },
                delisting_evidence=delist_ev,
            )
        ),
        as_of=_AS_OF,
        options=CatalogSyncOptions(thresholds=CircuitBreakerThresholds(max_us_retirements=2)),
    )
    assert threshold_plan.circuit_breaker_tripped
    assert any(
        a.kind is CatalogSyncAnomalyKind.CIRCUIT_BREAKER_TRIPPED for a in threshold_plan.anomalies
    )


def test_apply_monotonic_delisting_guard_preserves_existing_unless_overridden() -> None:
    existing = _us_inst("OLD", delisting_date=dt.date(2026, 9, 1))
    incoming_clear = _us_inst("OLD", delisting_date=None)

    preserved = apply_monotonic_delisting_guard(existing, incoming_clear)
    assert preserved.delisting_date == dt.date(2026, 9, 1)

    cleared = apply_monotonic_delisting_guard(existing, incoming_clear, allow_clear_delisting=True)
    assert cleared.delisting_date is None

    active = _us_inst("LIVE", delisting_date=None)
    retiring = _us_inst("LIVE", delisting_date=dt.date(2026, 12, 12))
    retired = apply_monotonic_delisting_guard(active, retiring)
    assert retired.delisting_date == dt.date(2026, 12, 12)


def test_wire_parsers_for_all_authorities() -> None:
    nasdaq = parse_nasdaq_listed_text(
        "Symbol|Security Name|Market Category|Test Issue|Financial Status|Round Lot Size|ETF\n"
        "AAPL|Apple Inc. - Common Stock|Q|N|N|100|N\n"
        "File Creation Time: 12142026\n"
    )
    assert set(nasdaq) == {"AAPL"}
    assert nasdaq["AAPL"].exchange == "Q"
    assert not nasdaq["AAPL"].is_etf

    other = parse_other_listed_text(
        "ACT Symbol|Security Name|Exchange|CQS Symbol|ETF|Round Lot Size|Test Issue|NASDAQ Symbol\n"
        "BRK.B|Berkshire Hathaway|N|BRK.B|N|100|N|BRK.B\n"
        "File Creation Time: 12142026\n"
    )
    assert "BRK-B" in other
    assert other["BRK-B"].exchange == "N"

    poly = parse_polygon_tickers_payload(
        [
            {
                "ticker": "BRK.B",
                "name": "Berkshire Hathaway Inc.",
                "primary_exchange": "XNYS",
                "type": "CS",
                "active": True,
                "list_date": "1996-05-09",
            }
        ]
    )
    assert poly["BRK-B"].listing_date == dt.date(1996, 5, 9)

    tiingo = parse_tiingo_supported_tickers_csv(
        "ticker,exchange,assetType,priceCurrency,startDate,endDate\n"
        "REU,NYSE,Stock,USD,2010-01-01,2018-06-01\n"
        "REU,NYSE,Stock,USD,2024-01-01,2026-12-11\n"
    )
    assert tiingo["REU"] == dt.date(2026, 12, 11)

    alpaca = parse_alpaca_assets_payload(
        [
            {"symbol": "REU", "status": "inactive", "tradable": False},
            {"symbol": "REU", "status": "active", "tradable": True},
        ]
    )
    assert alpaca["REU"] == (BrokerAssetStatus.ACTIVE, True)

    swaps, live_ids = parse_okx_instruments_payload(
        [
            {
                "instId": "BTC-USDT-SWAP",
                "instType": "SWAP",
                "settleCcy": "USDT",
                "instCategory": OKX_INST_CATEGORY_CRYPTO,
                "state": "live",
                "listTime": "1573718400000",
                "ctVal": "0.01",
            },
            {
                "instId": "BTC-USDT",
                "instType": "SPOT",
                "state": "live",
            },
        ]
    )
    assert "BTC" in swaps
    assert swaps["BTC"].ct_val == 0.01
    assert live_ids == frozenset({"BTC-USDT-SWAP", "BTC-USDT"})

    hl = parse_hyperliquid_meta_payload(
        {"universe": [{"name": "BTC", "isDelisted": False}, {"name": "DEAD", "isDelisted": True}]}
    )
    assert hl == {"BTC": False, "DEAD": True}
    hl_xyz = parse_hyperliquid_meta_payload(
        {"universe": [{"name": "NVDA", "isDelisted": False}]}, dex_prefix="xyz"
    )
    assert hl_xyz == {"xyz:NVDA": False}

    gate = parse_gate_futures_payload(
        [{"name": "BTC_USDT", "in_delisting": False}, {"name": "OLD_USDT", "in_delisting": True}]
    )
    assert gate == {"BTC_USDT": False, "OLD_USDT": True}

    lighter = parse_lighter_order_books_payload(
        {"order_books": [{"symbol": "ETH", "status": "active"}, {"symbol": "OLD", "status": "off"}]}
    )
    assert lighter == {"ETH": "active", "OLD": "off"}

    assert parse_tencent_quote_is_halted_or_zero_vol('v_pv_none_match="1";')
    assert parse_tencent_quote_is_halted_or_zero_vol('v_sh601059="1~Cinda~601059~0.00~0~0~0~0";')
    assert not parse_tencent_quote_is_halted_or_zero_vol(
        'v_sh600519="1~Moutai~600519~1500.00~1490.00~1495.00~12345~0";'
    )


class _StubResponse:
    def __init__(
        self,
        status_code: int,
        payload: Mapping[str, object] | None = None,
        headers: Mapping[str, str] | None = None,
        content: bytes = b"",
    ) -> None:
        self.status_code = status_code
        self.ok = status_code < 400
        self._payload = payload if payload is not None else {}
        self.headers = dict(headers or {})
        self.content = content

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")

    def json(self) -> Mapping[str, object]:
        return self._payload


class _StubSession:
    def __init__(self, responses: list[_StubResponse | Exception]) -> None:
        self._responses = list(responses)
        self.urls: list[str] = []
        self.headers_seen: list[Mapping[str, str] | None] = []
        self.params_seen: list[Mapping[str, str] | None] = []

    def get(
        self,
        url: str,
        *,
        params: Mapping[str, str] | None = None,
        headers: Mapping[str, str] | None = None,
        timeout: float = 0.0,
    ) -> _StubResponse:
        del timeout
        self.urls.append(url)
        self.headers_seen.append(headers)
        self.params_seen.append(params)
        nxt = self._responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt


def _fake_polygon_pacer(
    *,
    max_requests: int = 5,
    window_seconds: float = 61.0,
) -> tuple[_PolygonRequestPacer, list[float]]:
    now = [1000.0]
    sleeps: list[float] = []

    def _sleep(seconds: float) -> None:
        sleeps.append(seconds)
        now[0] += seconds

    pacer = _make_polygon_pacer(
        max_requests=max_requests,
        window_seconds=window_seconds,
        clock=lambda: now[0],
        sleep=_sleep,
    )
    return pacer, sleeps


def test_polygon_detail_enrichment_prefilters_ineligible_and_paces_requests() -> None:
    directory = {
        "AAPL": USEquityDirectoryEntry("AAPL", "Apple Inc.", "Q", False, False),
        "NEWIPO": USEquityDirectoryEntry("NEWIPO", "New IPO Inc.", "Q", False, False),
        "VOO": USEquityDirectoryEntry("VOO", "Vanguard S&P 500 ETF", "P", True, False),
        "NICHE": USEquityDirectoryEntry("NICHE", "Niche Leveraged ETF", "P", True, False),
        "OTCX": USEquityDirectoryEntry("OTCX", "OTC Pink Corp", "O", False, False),
        "JNKW": USEquityDirectoryEntry("JNKW", "Junk Corp Warrant", "Q", False, False),
        "ZTEST": USEquityDirectoryEntry("ZTEST", "Nasdaq Test Issue", "Q", False, True),
    }
    active_reference = {
        "AAPL": USEquityReferenceTicker("AAPL", "Apple Inc.", "XNAS", "CS", True, None),
        "NEWIPO": USEquityReferenceTicker("NEWIPO", "New IPO Inc.", "XNAS", "CS", True, None),
        "VOO": USEquityReferenceTicker("VOO", "Vanguard S&P 500 ETF", "ARCX", "ETF", True, None),
        "NICHE": USEquityReferenceTicker("NICHE", "Niche Leveraged ETF", "ARCX", "ETF", True, None),
        "OTCX": USEquityReferenceTicker("OTCX", "OTC Pink Corp", "OTCM", "CS", True, None),
        "JNKW": USEquityReferenceTicker("JNKW", "Junk Corp Warrant", "XNAS", "CS", True, None),
        "ZTEST": USEquityReferenceTicker("ZTEST", "Nasdaq Test Issue", "XNAS", "CS", True, None),
    }
    stub = _StubSession(
        [
            _StubResponse(200, {"results": {"list_date": "2026-12-10"}}),
            _StubResponse(200, {"results": {"list_date": "2010-09-09"}}),
        ]
    )
    pacer, sleeps = _fake_polygon_pacer(max_requests=1, window_seconds=61.0)
    enriched = _enrich_missing_us_listing_dates(
        cast(requests.Session, stub),
        "test-key",
        _DetailEnrichmentContext(
            directory=directory,
            active_reference=active_reference,
            existing_us_tickers=frozenset({"AAPL"}),
            as_of=_AS_OF,
            allowlisted_etfs=frozenset({"VOO"}),
        ),
        pacer=pacer,
    )

    assert stub.urls == [
        "https://api.polygon.io/v3/reference/tickers/NEWIPO",
        "https://api.polygon.io/v3/reference/tickers/VOO",
    ]
    assert enriched["NEWIPO"].listing_date == dt.date(2026, 12, 10)
    assert enriched["VOO"].listing_date == dt.date(2010, 9, 9)
    assert enriched["NICHE"].listing_date is None
    assert sleeps == [pytest.approx(61.0)]


def _rename_events(*events: tuple[str, str]) -> _StubResponse:
    rows = [
        {"type": "ticker_change", "date": date, "ticker_change": {"ticker": ticker}}
        for date, ticker in events
    ]
    return _StubResponse(200, {"results": {"events": rows}})


@pytest.mark.parametrize(
    ("events", "listed_from"),
    [
        (
            _rename_events(("2026-12-02", "AATD"), ("2024-03-01", "BOLD")),
            dt.date(2026, 12, 2),
        ),
        (_rename_events(("2026-12-02", "AATD"), ("2024-03-01", "NOTHELD")), None),
        (_rename_events(("2024-03-01", "BOLD"), ("2099-01-01", "AATD")), None),
        (_rename_events(("2026-12-02", "AATD")), None),
        (_StubResponse(200, {"results": {"name": "New Co"}}), None),
        (_StubResponse(404), None),
    ],
    ids=[
        "cataloged-predecessor",
        "unknown-predecessor",
        "not-yet",
        "no-predecessor",
        "no-events",
        "no-record",
    ],
)
def test_renamed_ticker_is_admitted_only_on_a_record_naming_a_cataloged_predecessor(
    events: _StubResponse, listed_from: dt.date | None
) -> None:
    directory = {"AATD": USEquityDirectoryEntry("AATD", "Serapha Bio", "Q", False, False)}
    stub = _StubSession([_StubResponse(200, {"results": {}}), events])
    pacer, _ = _fake_polygon_pacer()
    reference = _enrich_missing_us_listing_dates(
        cast(requests.Session, stub),
        "test-key",
        _DetailEnrichmentContext(
            directory=directory,
            active_reference={
                "AATD": USEquityReferenceTicker("AATD", "Serapha Bio", "XNAS", "CS", True, None)
            },
            existing_us_tickers=frozenset({"BOLD"}),
            as_of=_AS_OF,
        ),
        pacer=pacer,
    )

    plan = plan_daily_catalog_sync(
        [_us_inst("BOLD")],
        DailySyncInputs(us_equity=USEquityAuthoritySnapshot(directory, reference, {})),
        as_of=_AS_OF,
    )

    added = {a.instrument_id: a.listing_date for a in plan.additions}
    assert added == ({} if listed_from is None else {"AATD": listed_from})


def test_polygon_detail_list_date_retries_429_and_fails_loud_after_max_retries() -> None:
    stub = _StubSession(
        [
            _StubResponse(429, {}, headers={"Retry-After": "2"}),
            _StubResponse(429, {}),
            _StubResponse(200, {"results": {"list_date": "2026-12-11"}}),
        ]
    )
    pacer, sleeps = _fake_polygon_pacer(max_requests=5, window_seconds=61.0)
    listed = _fetch_polygon_ticker_detail_list_date(
        cast(requests.Session, stub),
        "test-key",
        "NEWIPO",
        pacer=pacer,
    )
    assert listed == dt.date(2026, 12, 11)
    assert sleeps == [2.0, 30.0]

    always_429 = _StubSession([_StubResponse(429, {}) for _ in range(5)])
    fail_pacer, fail_sleeps = _fake_polygon_pacer(max_requests=5, window_seconds=61.0)
    with pytest.raises(requests.HTTPError):
        _fetch_polygon_ticker_detail_list_date(
            cast(requests.Session, always_429),
            "test-key",
            "NEWIPO",
            pacer=fail_pacer,
        )
    assert fail_sleeps == [15.0, 30.0, 60.0, 120.0]


def test_polygon_active_and_inactive_share_rolling_window_and_retry_429() -> None:
    # 6 active pages + 1 inactive lookup share ONE 5-req/61s rolling window and survive 429s.
    responses: list[_StubResponse | Exception] = []
    for page in range(1, 7):
        next_url = (
            f"https://api.polygon.io/v3/reference/tickers?cursor=page{page + 1}"
            if page < 6
            else None
        )
        responses.append(
            _StubResponse(
                200,
                {
                    "results": [
                        {
                            "ticker": f"T{page}",
                            "name": f"Ticker {page}",
                            "primary_exchange": "XNAS",
                            "type": "CS",
                            "active": True,
                        }
                    ],
                    **({"next_url": next_url} if next_url else {}),
                },
            )
        )
    # Inactive lookup hits one 429 with Retry-After before returning the delisted row.
    responses.append(_StubResponse(429, {}, headers={"Retry-After": "5"}))
    responses.append(
        _StubResponse(
            200,
            {
                "results": [
                    {"ticker": "DEADX", "delisted_utc": "2026-12-10T00:00:00Z"},
                    {"ticker": "DEADX", "delisted_utc": "2026-12-20T00:00:00Z"},
                ]
            },
        )
    )
    stub = _StubSession(responses)
    pacer, sleeps = _fake_polygon_pacer(max_requests=5, window_seconds=61.0)

    active = _fetch_polygon_active_tickers(cast(requests.Session, stub), "secret-key", pacer=pacer)
    assert set(active) == {"T1", "T2", "T3", "T4", "T5", "T6"}
    # Page 6 waited for the first 61s rolling window to clear.
    assert sleeps == [pytest.approx(61.0)]

    delisted_date = _fetch_polygon_inactive_delisted_date(
        cast(requests.Session, stub), "secret-key", "DEADX", _AS_OF, pacer=pacer
    )
    assert delisted_date == dt.date(2026, 12, 10)
    assert sleeps == [pytest.approx(61.0), 5.0]
    assert len(stub.urls) == 8


def test_polygon_active_tickers_rejects_unexpected_next_url_origin() -> None:
    evil_stub = _StubSession(
        [
            _StubResponse(
                200,
                {
                    "results": [
                        {
                            "ticker": "AAPL",
                            "name": "Apple Inc.",
                            "primary_exchange": "XNAS",
                            "type": "CS",
                            "active": True,
                        }
                    ],
                    "next_url": "https://evil.example/v3/reference/tickers?cursor=1",
                },
            )
        ]
    )
    with pytest.raises(ValueError, match="unexpected origin"):
        _fetch_polygon_active_tickers(cast(requests.Session, evil_stub), "secret-key")
    assert evil_stub.urls == ["https://api.polygon.io/v3/reference/tickers"]

    ok_stub = _StubSession(
        [
            _StubResponse(
                200,
                {
                    "results": [
                        {
                            "ticker": "AAPL",
                            "name": "Apple Inc.",
                            "primary_exchange": "XNAS",
                            "type": "CS",
                            "active": True,
                        }
                    ],
                    "next_url": "https://api.polygon.io/v3/reference/tickers?cursor=page2",
                },
            ),
            _StubResponse(
                200,
                {
                    "results": [
                        {
                            "ticker": "MSFT",
                            "name": "Microsoft Corp.",
                            "primary_exchange": "XNAS",
                            "type": "CS",
                            "active": True,
                        }
                    ],
                },
            ),
        ]
    )
    rows = _fetch_polygon_active_tickers(cast(requests.Session, ok_stub), "secret-key")
    assert set(rows) == {"AAPL", "MSFT"}


def test_sse_listing_and_delisted_skip_empty_and_whitespace_codes() -> None:
    listing_stub = _StubSession(
        [
            _StubResponse(
                200,
                {
                    "result": [
                        {"A_STOCK_CODE": "", "LIST_DATE": "2020-01-01"},
                        {"A_STOCK_CODE": "   ", "LIST_DATE": "2020-01-01"},
                        {"A_STOCK_CODE": "600519", "LIST_DATE": "2001-08-27"},
                    ]
                },
            ),
            _StubResponse(200, {"result": []}),
        ]
    )
    listed = _fetch_sse_listing_dates(cast(requests.Session, listing_stub))
    assert listed == {"600519": dt.date(2001, 8, 27)}
    assert "000000" not in listed

    delist_stub = _StubSession(
        [
            _StubResponse(
                200,
                {
                    "result": [
                        {"COMPANY_CODE": "", "DELIST_DATE": "2026-10-19"},
                        {"COMPANY_CODE": "   ", "DELIST_DATE": "2026-10-19"},
                        {"COMPANY_CODE": "601059", "DELIST_DATE": "2026-10-19"},
                    ]
                },
            )
        ]
    )
    delisted = _fetch_sse_delisted(cast(requests.Session, delist_stub))
    assert delisted == {"601059": dt.date(2026, 10, 19)}
    assert "000000" not in delisted


def test_parse_nasdaq_trade_halts_rss_extracts_open_halts_and_rejects_dtd() -> None:
    rss = """<?xml version="1.0" encoding="utf-8"?>
<rss xmlns:ndaq="http://www.nasdaqtrader.com/" version="2.0">
  <channel>
    <ndaq:numItems>4</ndaq:numItems>
    <item>
      <ndaq:HaltDate>02/22/2019</ndaq:HaltDate>
      <ndaq:IssueSymbol>SVA</ndaq:IssueSymbol>
      <ndaq:ResumptionDate />
    </item>
    <item>
      <ndaq:HaltDate>09/12/2025</ndaq:HaltDate>
      <ndaq:IssueSymbol>OST</ndaq:IssueSymbol>
      <ndaq:ResumptionDate></ndaq:ResumptionDate>
    </item>
    <item>
      <ndaq:HaltDate>12/14/2026</ndaq:HaltDate>
      <ndaq:IssueSymbol>RESUMED</ndaq:IssueSymbol>
      <ndaq:ResumptionDate>12/14/2026</ndaq:ResumptionDate>
    </item>
    <item>
      <ndaq:HaltDate>10/01/2025</ndaq:HaltDate>
      <ndaq:IssueSymbol>SVA</ndaq:IssueSymbol>
      <ndaq:ResumptionDate />
    </item>
  </channel>
</rss>"""
    parsed = parse_nasdaq_trade_halts_rss(rss.encode())
    assert parsed == {
        "SVA": dt.date(2019, 2, 22),
        "OST": dt.date(2025, 9, 12),
    }

    dtd_xml = '<!DOCTYPE foo [<!ENTITY xxe "bad">]><rss><channel></channel></rss>'
    with pytest.raises(DefusedXmlException):
        parse_nasdaq_trade_halts_rss(dtd_xml.encode())


def test_plan_us_equity_halts_sets_resumes_and_preserves_on_feed_outage() -> None:
    sva = _us_inst("SVA", listing_date=dt.date(2003, 11, 3))
    resumed = CanonicalInstrument(
        instrument_id="RESUMED",
        asset_class=AssetClass.US_EQUITY,
        name="Resumed Corp.",
        exchange="Q",
        currency="USD",
        display_name="Resumed Corp.",
        listing_date=dt.date(2020, 1, 2),
        halted_since=dt.date(2026, 10, 1),
    )
    aapl = _us_inst("AAPL")
    directory = {
        sym: USEquityDirectoryEntry(sym, f"{sym} Corp.", "Q", False, False)
        for sym in ("SVA", "RESUMED", "AAPL")
    }
    active_ref = {
        sym: USEquityReferenceTicker(sym, f"{sym} Corp.", "XNAS", "CS", True, dt.date(2020, 1, 2))
        for sym in ("SVA", "RESUMED", "AAPL")
    }

    # Feed present: marks SVA halted since 2019-02-22 and clears RESUMED.
    plan = plan_daily_catalog_sync(
        [sva, resumed, aapl],
        DailySyncInputs(
            us_equity=USEquityAuthoritySnapshot(
                directory=directory,
                active_reference=active_ref,
                delisting_evidence={},
                open_halts={"SVA": dt.date(2019, 2, 22)},
            )
        ),
        as_of=_AS_OF,
    )
    assert [(u.instrument_id, u.halted_since) for u in plan.halt_updates] == [
        ("RESUMED", None),
        ("SVA", dt.date(2019, 2, 22)),
    ]

    # Feed unavailable (open_halts=None): emits zero halt updates and never clears RESUMED.
    outage_plan = plan_daily_catalog_sync(
        [sva, resumed, aapl],
        DailySyncInputs(
            us_equity=USEquityAuthoritySnapshot(
                directory=directory,
                active_reference=active_ref,
                delisting_evidence={},
                open_halts=None,
            )
        ),
        as_of=_AS_OF,
    )
    assert outage_plan.halt_updates == ()
    assert CatalogSyncAnomalyKind.UNAVAILABLE_AUTHORITY in {a.kind for a in outage_plan.anomalies}
    assert CatalogSyncAnomalyKind.UNAVAILABLE_AUTHORITY not in {a.kind for a in plan.anomalies}

    # Static seed migration preserves live-synced halted_since via apply_monotonic_delisting_guard.
    guarded = apply_monotonic_delisting_guard(resumed, _us_inst("RESUMED"))
    assert guarded.halted_since == dt.date(2026, 10, 1)


def _xlsx_bytes(frame: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    frame.to_excel(buf, index=False)
    return buf.getvalue()


class _FakeTushareClient:
    def __init__(
        self,
        catalog: Mapping[str, StockBasicRecord] | None = None,
        *,
        error: Exception | None = None,
    ) -> None:
        self._catalog = dict(catalog or {})
        self._error = error
        self.calls = 0

    def fetch_stock_basic_catalog(self) -> Mapping[str, StockBasicRecord]:
        self.calls += 1
        if self._error is not None:
            raise self._error
        return dict(self._catalog)


def test_szse_retries_connection_reset_with_browser_headers_before_falling_back() -> None:
    listed_xlsx = _xlsx_bytes(
        pd.DataFrame({"A股代码": ["000001", "300750"], "A股上市日期": ["1991-04-03", "2018-06-11"]})
    )
    delist_xlsx = _xlsx_bytes(
        pd.DataFrame({"证券代码": ["000040"], "终止上市日期": ["2024-06-27"]})
    )
    reset_err = requests.ConnectionError(ConnectionResetError(104, "Connection reset by peer"))
    stub = _StubSession(
        [
            reset_err,
            _StubResponse(200, content=listed_xlsx),
            _StubResponse(200, content=delist_xlsx),
        ]
    )
    sleeps: list[float] = []

    listed, delisted = _fetch_szse_authority_tables(
        cast(requests.Session, stub),
        tushare_token="",
        sleep=sleeps.append,
    )

    assert listed == {"000001": dt.date(1991, 4, 3), "300750": dt.date(2018, 6, 11)}
    assert delisted == {"000040": dt.date(2024, 6, 27)}
    assert sleeps == [1.0]
    reports = [(p["CATALOGID"], p["TABKEY"]) for p in stub.params_seen if p is not None]
    assert reports == [("1110", "tab1"), ("1110", "tab1"), ("1793_ssgs", "tab2")]
    assert all(url == SZSE_REPORT_URL for url in stub.urls)
    assert all(
        hdrs is not None and "Mozilla/5.0" in hdrs.get("User-Agent", "") and "Referer" in hdrs
        for hdrs in stub.headers_seen
    )


def test_szse_tls_reset_falls_back_to_tushare_stock_basic_over_https() -> None:
    reset_err = requests.ConnectionError(ConnectionResetError(104, "Connection reset by peer"))
    stub = _StubSession([reset_err, reset_err, reset_err])
    tushare = _FakeTushareClient(
        {
            "000001.SZ": StockBasicRecord(
                ts_code="000001.SZ",
                symbol="000001",
                industry="银行",
                market="主板",
                list_status="L",
                list_date=dt.date(1991, 4, 3),
                delist_date=None,
            ),
            "000040.SZ": StockBasicRecord(
                ts_code="000040.SZ",
                symbol="000040",
                industry="电力",
                market="主板",
                list_status="D",
                list_date=dt.date(1994, 8, 8),
                delist_date=dt.date(2024, 6, 27),
            ),
            "600519.SH": StockBasicRecord(
                ts_code="600519.SH",
                symbol="600519",
                industry="白酒",
                market="主板",
                list_status="L",
                list_date=dt.date(2001, 8, 27),
                delist_date=None,
            ),
        }
    )
    sleeps: list[float] = []

    listed, delisted = _fetch_szse_authority_tables(
        cast(requests.Session, stub),
        tushare_client=cast(TushareSource, tushare),
        sleep=sleeps.append,
    )

    assert listed == {"000001": dt.date(1991, 4, 3)}
    assert delisted == {"000040": dt.date(2024, 6, 27)}
    assert "600519" not in listed
    assert tushare.calls == 1
    assert sleeps == [1.0, 2.0]
    assert stub.urls == [SZSE_REPORT_URL, SZSE_REPORT_URL, SZSE_REPORT_URL]

    # When both SZSE and Tushare fail, propagate loudly (never swallow outages).
    failing_stub = _StubSession([reset_err, reset_err, reset_err])
    failing_tushare = _FakeTushareClient(error=RuntimeError("tushare down"))
    with pytest.raises(RuntimeError, match="tushare down"):
        _fetch_szse_authority_tables(
            cast(requests.Session, failing_stub),
            tushare_client=cast(TushareSource, failing_tushare),
            sleep=lambda _: None,
        )


def test_szse_tls_reset_without_tushare_fails_loud_and_stays_on_https(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("TUSHARE_TOKEN", raising=False)
    reset_err = requests.ConnectionError(ConnectionResetError(104, "Connection reset by peer"))
    stub = _StubSession([reset_err, reset_err, reset_err])

    with pytest.raises(requests.ConnectionError):
        _fetch_szse_authority_tables(cast(requests.Session, stub), sleep=lambda _: None)

    assert stub.urls
    assert all(url.startswith("https://") for url in stub.urls)


def test_szse_unreadable_workbook_falls_back_with_the_passed_tushare_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("TUSHARE_TOKEN", raising=False)

    class _TushareSession(_StubSession):
        def post(self, url: str, *, json: object, timeout: float) -> _StubResponse:
            del url, json, timeout
            table = {
                "fields": ["ts_code", "symbol", "list_status", "list_date"],
                "items": [["000001.SZ", "000001", "L", "19910403"]],
            }
            return _StubResponse(200, {"code": 0, "data": table})

    stub = _TushareSession([_StubResponse(200, content=b"<html>blocked</html>")])

    listed, _ = _fetch_szse_authority_tables(
        cast(requests.Session, stub), tushare_token="test-token", sleep=lambda _: None
    )

    assert listed == {"000001": dt.date(1991, 4, 3)}


@pytest.mark.parametrize(
    ("listed_codes", "content", "expected", "tushare_calls"),
    [
        (["000002"], None, {"000002": dt.date(1991, 1, 29)}, 0),
        ([], None, {"000001": dt.date(1991, 4, 3)}, 1),
        ([], b"PK\x03\x04 truncated", {"000001": dt.date(1991, 4, 3)}, 1),
    ],
    ids=["official-wins", "empty-listing", "truncated-workbook"],
)
def test_szse_uses_tushare_only_when_the_official_listing_is_unusable(
    listed_codes: list[str],
    content: bytes | None,
    expected: dict[str, dt.date],
    tushare_calls: int,
) -> None:
    listing = pd.DataFrame(
        {"A股代码": listed_codes, "A股上市日期": ["1991-01-29"] * len(listed_codes)}
    )
    delisting = pd.DataFrame({"证券代码": [], "终止上市日期": []})
    stub = _StubSession(
        [
            _StubResponse(200, content=content or _xlsx_bytes(listing)),
            _StubResponse(200, content=_xlsx_bytes(delisting)),
        ]
    )
    tushare = _FakeTushareClient(
        {
            "000001.SZ": StockBasicRecord(
                "000001.SZ", "000001", None, None, "L", dt.date(1991, 4, 3), None
            )
        }
    )

    listed, _ = _fetch_szse_authority_tables(
        cast(requests.Session, stub), tushare_client=cast(TushareSource, tushare)
    )

    assert listed == expected
    assert tushare.calls == tushare_calls


def test_retirements_and_additions_trip_the_breaker_only_above_their_maximum() -> None:
    us = USEquityAuthoritySnapshot(
        directory={"NEWIPO": USEquityDirectoryEntry("NEWIPO", "New IPO Inc.", "Q", False, False)},
        active_reference={
            "NEWIPO": USEquityReferenceTicker(
                "NEWIPO", "New IPO Inc.", "XNAS", "CS", True, dt.date(2026, 12, 10)
            )
        },
        delisting_evidence={
            "DELX": DelistingEvidence(
                in_exchange_directory=False,
                broker_status=BrokerAssetStatus.INACTIVE,
                broker_tradable=False,
                reference_delisted_date=dt.date(2026, 12, 11),
                reference_active=False,
                eod_last_bar_date=dt.date(2026, 12, 10),
            )
        },
    )
    a_share = AShareAuthoritySnapshot(
        csi300_constituents=(),
        delisting_evidence=(
            AShareDelistingEvidence(
                symbol="601059",
                in_exchange_delisted_list=True,
                halted_or_zero_vol_quote=True,
                delisting_date=dt.date(2026, 10, 19),
                detail="SSE delisted + zero-vol quote",
            ),
        ),
        exchange_directory_count=5100,
    )

    plan = plan_daily_catalog_sync(
        [_us_inst("DELX"), _ashare_inst("601059")],
        DailySyncInputs(us_equity=us, a_share=a_share),
        as_of=_AS_OF,
        options=CatalogSyncOptions(
            thresholds=CircuitBreakerThresholds(
                max_us_retirements=1, max_us_additions=1, max_ashare_retirements=0
            )
        ),
    )

    assert len(plan.retirements) == 2
    assert len(plan.additions) == 1
    assert [
        a.asset_class
        for a in plan.anomalies
        if a.kind is CatalogSyncAnomalyKind.CIRCUIT_BREAKER_TRIPPED
    ] == [AssetClass.A_SHARE]


def test_canonical_instrument_cannot_be_mutated_after_planning() -> None:
    instrument = _us_inst("AAPL")

    with pytest.raises(ValueError, match="frozen"):
        instrument.delisting_date = _AS_OF


def test_ashare_circuit_breaker_trips_on_single_exchange_empty_directory() -> None:
    # SSE returned 2200 rows, but SZSE returned 0 rows: combined count is >0, yet breaker MUST trip.
    snapshot = AShareAuthoritySnapshot(
        csi300_constituents=(
            AShareCsiConstituent("600000", "600000.SH", "Pudong Dev", "SH", dt.date(1999, 11, 10)),
        ),
        delisting_evidence=(),
        exchange_directory_count=2200,
        sse_directory_count=2200,
        szse_directory_count=0,
    )
    plan = plan_daily_catalog_sync([], DailySyncInputs(a_share=snapshot), as_of=_AS_OF)

    assert plan.circuit_breaker_tripped
    assert any(
        a.kind is CatalogSyncAnomalyKind.EMPTY_AUTHORITY and a.symbol == "SZSE_DIRECTORY"
        for a in plan.anomalies
    )

    # Pure projection helper ignores non-.SZ rows and malformed codes.
    listed, delisted = parse_tushare_szse_stock_basic(
        {
            "bad.SZ": StockBasicRecord("bad.SZ", "bad", None, None, "L", dt.date(2020, 1, 1), None),
            "300750.SZ": StockBasicRecord(
                "300750.SZ", "300750", None, None, "L", dt.date(2018, 6, 11), None
            ),
        }
    )
    assert listed == {"300750": dt.date(2018, 6, 11)}
    assert delisted == {}


class _PaperKeySession:
    """Serves the earlier authorities empty; Alpaca answers this paper key on its paper host."""

    def __init__(self) -> None:
        self.alpaca_status: list[int] = []

    def get(self, url: str, **_: object) -> requests.Response:
        response = requests.Response()
        response.url = url
        response.status_code = 200
        response._content = b'{"results": []}'
        if "nasdaqtrader.com" in url:
            response._content = b"Symbol|Security Name\nFile Creation Time: 1216202603:01|||||||\n"
        if "alpaca.markets" in url:
            response.status_code = 200 if url.startswith("https://paper-api.") else 401
            self.alpaca_status.append(response.status_code)
            response._content = b"[]"
        if "tiingo" in url:
            raise _ReachedTiingoError
        return response


class _ReachedTiingoError(Exception):
    pass


def test_us_equity_snapshot_asks_alpaca_on_the_host_that_accepts_the_paper_key() -> None:
    session = _PaperKeySession()

    with pytest.raises(_ReachedTiingoError):
        fetch_us_equity_authority_snapshot(
            [],
            USEquityAuthorityCredentials("polygon", "key", "secret"),
            as_of=dt.date(2026, 12, 16),
            session=cast(requests.Session, session),
        )

    assert session.alpaca_status == [200, 200]


def test_default_sync_admits_primary_us_etfs_and_rejects_single_authority_or_etn() -> None:
    directory = {
        "SCHD": USEquityDirectoryEntry("SCHD", "Schwab US Dividend Equity ETF", "P", True, False),
        "PFF": USEquityDirectoryEntry(
            "PFF", "iShares Preferred and Income Securities ETF", "Q", True, False
        ),
        "ONEAUTH": USEquityDirectoryEntry("ONEAUTH", "Non-ETF Dir Row", "P", False, False),
        "ETN1": USEquityDirectoryEntry("ETN1", "Barclays ETN", "P", True, False),
        "ETFW-W": USEquityDirectoryEntry("ETFW-W", "Junk ETF Warrant", "P", True, False),
    }
    active_ref = {
        "SCHD": USEquityReferenceTicker(
            "SCHD", "Schwab US Dividend Equity ETF", "ARCX", "ETF", True, dt.date(2011, 10, 20)
        ),
        "PFF": USEquityReferenceTicker(
            "PFF",
            "iShares Preferred and Income Securities ETF",
            "XNAS",
            "ETF",
            True,
            dt.date(2007, 3, 30),
        ),
        "ONEAUTH": USEquityReferenceTicker(
            "ONEAUTH", "Mismatch ETF", "ARCX", "ETF", True, dt.date(2020, 1, 2)
        ),
        "ETN1": USEquityReferenceTicker(
            "ETN1", "Barclays ETN", "ARCX", "ETN", True, dt.date(2020, 1, 2)
        ),
        "ETFW-W": USEquityReferenceTicker(
            "ETFW-W", "Junk ETF Warrant", "ARCX", "ETF", True, dt.date(2020, 1, 2)
        ),
    }
    plan = plan_daily_catalog_sync(
        [],
        DailySyncInputs(
            us_equity=USEquityAuthoritySnapshot(
                directory=directory, active_reference=active_ref, delisting_evidence={}
            )
        ),
        as_of=_AS_OF,
    )

    added_by_id = {a.instrument_id: a for a in plan.additions}
    assert set(added_by_id) == {"SCHD", "PFF"}
    assert added_by_id["SCHD"].exchange == "P"
    assert added_by_id["SCHD"].listing_date == dt.date(2011, 10, 20)
    assert added_by_id["PFF"].exchange == "Q"


def test_renamed_ticker_checks_polygon_before_tiingo_fallback() -> None:
    starts, ends = parse_tiingo_supported_tickers_dates(
        "ticker,exchange,assetType,priceCurrency,startDate,endDate\n"
        "META,NASDAQ,Stock,USD,2012-05-18,2026-12-23\n"
        "ENGY,NASDAQ,Stock,USD,2015-01-01,2026-12-23\n"
        "SCHD,NYSE ARCA,ETF,USD,2011-10-20,2026-12-23\n"
        "REU,NYSE,Stock,USD,2010-01-01,2018-06-01\n"
        "REU,NYSE,Stock,USD,2024-01-01,2026-12-23\n"
    )
    assert starts == {
        "META": dt.date(2012, 5, 18),
        "ENGY": dt.date(2015, 1, 1),
        "SCHD": dt.date(2011, 10, 20),
        "REU": dt.date(2024, 1, 1),
    }
    assert ends == {
        "META": dt.date(2026, 12, 23),
        "ENGY": dt.date(2026, 12, 23),
        "SCHD": dt.date(2026, 12, 23),
        "REU": dt.date(2026, 12, 23),
    }

    directory = {
        "ENGY": USEquityDirectoryEntry("ENGY", "Energy New Inc", "Q", False, False),
        "META": USEquityDirectoryEntry("META", "Meta Platforms", "Q", False, False),
        "SCHD": USEquityDirectoryEntry("SCHD", "Schwab Dividend ETF", "P", True, False),
    }
    active_ref = {
        "ENGY": USEquityReferenceTicker("ENGY", "Energy New Inc", "XNAS", "CS", True, None),
        "META": USEquityReferenceTicker("META", "Meta Platforms", "XNAS", "CS", True, None),
        "SCHD": USEquityReferenceTicker("SCHD", "Schwab Dividend ETF", "ARCX", "ETF", True, None),
    }
    # Sorted: ENGY (uncorroborated rename), META (cataloged rename from FB), SCHD (Tiingo).
    stub = _StubSession(
        [
            _StubResponse(200, {"results": {}}),
            _StubResponse(
                200,
                {
                    "results": {
                        "events": [
                            {"date": "2015-01-01", "ticker_change": {"ticker": "UNKN"}},
                            {"date": "2026-12-10", "ticker_change": {"ticker": "ENGY"}},
                        ]
                    }
                },
            ),
            _StubResponse(200, {"results": {}}),
            _StubResponse(
                200,
                {
                    "results": {
                        "events": [
                            {"date": "2012-05-18", "ticker_change": {"ticker": "FB"}},
                            {"date": "2022-06-09", "ticker_change": {"ticker": "META"}},
                        ]
                    }
                },
            ),
            _StubResponse(200, {"results": {}}),
            _StubResponse(200, {"results": {"events": []}}),
        ]
    )
    pacer, _ = _fake_polygon_pacer()
    enriched = _enrich_missing_us_listing_dates(
        cast(requests.Session, stub),
        "test-key",
        _DetailEnrichmentContext(
            directory=directory,
            active_reference=active_ref,
            existing_us_tickers=frozenset({"FB"}),
            as_of=_AS_OF,
            tiingo_start_dates=starts,
            max_detail_lookups=10,
        ),
        pacer=pacer,
    )

    # Renamed META gets rename change date and renamed_from="FB", NOT Tiingo's 2012-05-18.
    assert enriched["META"].listing_date == dt.date(2022, 6, 9)
    assert enriched["META"].renamed_from == "FB"
    # Uncorroborated rename ENGY stays unadmitted and does NOT fall back to Tiingo.
    assert enriched["ENGY"].listing_date is None
    assert enriched["ENGY"].renamed_from is None
    # Non-renamed ETF SCHD falls back to Tiingo startDate once Polygon detail + events are empty.
    assert enriched["SCHD"].listing_date == dt.date(2011, 10, 20)
    assert enriched["SCHD"].renamed_from is None
    assert stub.urls == [
        "https://api.polygon.io/v3/reference/tickers/ENGY",
        "https://api.polygon.io/vX/reference/tickers/ENGY/events",
        "https://api.polygon.io/v3/reference/tickers/META",
        "https://api.polygon.io/vX/reference/tickers/META/events",
        "https://api.polygon.io/v3/reference/tickers/SCHD",
        "https://api.polygon.io/vX/reference/tickers/SCHD/events",
    ]


def test_polygon_detail_enrichment_rotates_cursor_to_prevent_starvation() -> None:
    permanent_misses = [f"A{i:03d}" for i in range(120)]
    resolvable = {"Z001": dt.date(2025, 3, 15), "Z002": dt.date(2025, 6, 20)}
    all_tickers = [*permanent_misses, *sorted(resolvable)]
    directory = {t: USEquityDirectoryEntry(t, f"{t} Corp", "Q", False, False) for t in all_tickers}
    active_ref = {
        t: USEquityReferenceTicker(t, f"{t} Corp", "XNAS", "CS", True, None) for t in all_tickers
    }

    class _RoutingSession:
        def __init__(self) -> None:
            self.detail_tickers: list[str] = []

        def get(self, url: str, **_: object) -> _StubResponse:
            if url.endswith("/events"):
                return _StubResponse(200, {"results": {"events": []}})
            ticker = url.rsplit("/", 1)[-1]
            self.detail_tickers.append(ticker)
            found = resolvable.get(ticker)
            if found is not None:
                return _StubResponse(200, {"results": {"list_date": found.isoformat()}})
            return _StubResponse(200, {"results": {}})

    discovered: dict[str, dt.date] = {}
    for day_offset in range(3):
        session = _RoutingSession()
        pacer, _ = _fake_polygon_pacer()
        enriched = _enrich_missing_us_listing_dates(
            cast(requests.Session, session),
            "test-key",
            _DetailEnrichmentContext(
                directory=directory,
                active_reference=active_ref,
                existing_us_tickers=frozenset(),
                as_of=_AS_OF + dt.timedelta(days=day_offset),
                max_detail_lookups=50,
            ),
            pacer=pacer,
        )
        assert len(session.detail_tickers) == 50
        for ticker in resolvable:
            found_date = enriched[ticker].listing_date
            if found_date is not None:
                discovered[ticker] = found_date

    # Within ceil(122 / 50) = 3 daily runs, both tail tickers are reached despite 120 misses.
    assert discovered == resolvable


def test_plan_classifies_addition_backlog_separately_from_safety_breakers() -> None:
    snapshot = AShareAuthoritySnapshot(
        csi300_constituents=(
            AShareCsiConstituent("600519", "600519.SH", "贵州茅台", "SH", dt.date(2001, 8, 27)),
        ),
        exchange_listings=(
            AShareCsiConstituent("000006", "000006.SZ", "深振业A", "SZ", dt.date(1992, 4, 27)),
            AShareCsiConstituent("600999", "600999.SH", "招商证券", "SH", dt.date(2009, 11, 17)),
        ),
        delisting_evidence=(
            AShareDelistingEvidence(
                symbol="601059",
                in_exchange_delisted_list=True,
                halted_or_zero_vol_quote=True,
                delisting_date=dt.date(2026, 10, 19),
                detail="SSE delisted + 0-vol",
            ),
        ),
        exchange_directory_count=5100,
    )
    existing = [_ashare_inst("600519"), _ashare_inst("601059")]

    backlog_only = plan_daily_catalog_sync(
        existing,
        DailySyncInputs(a_share=snapshot),
        as_of=_AS_OF,
        options=CatalogSyncOptions(thresholds=CircuitBreakerThresholds(max_ashare_additions=1)),
    )
    assert backlog_only.circuit_breaker_tripped is True
    assert backlog_only.safety_breaker_tripped is False
    assert backlog_only.addition_backlog_classes == frozenset({AssetClass.A_SHARE})

    retirement_and_backlog = plan_daily_catalog_sync(
        existing,
        DailySyncInputs(a_share=snapshot),
        as_of=_AS_OF,
        options=CatalogSyncOptions(
            thresholds=CircuitBreakerThresholds(max_ashare_additions=1, max_ashare_retirements=0)
        ),
    )
    assert retirement_and_backlog.circuit_breaker_tripped is True
    assert retirement_and_backlog.safety_breaker_tripped is True
    assert retirement_and_backlog.addition_backlog_classes == frozenset({AssetClass.A_SHARE})

    empty_and_backlog = plan_daily_catalog_sync(
        existing,
        DailySyncInputs(
            a_share=AShareAuthoritySnapshot(
                csi300_constituents=snapshot.csi300_constituents,
                exchange_listings=snapshot.exchange_listings,
                delisting_evidence=(),
                exchange_directory_count=2200,
                sse_directory_count=2200,
                szse_directory_count=0,
            )
        ),
        as_of=_AS_OF,
        options=CatalogSyncOptions(thresholds=CircuitBreakerThresholds(max_ashare_additions=1)),
    )
    assert empty_and_backlog.circuit_breaker_tripped is True
    assert empty_and_backlog.safety_breaker_tripped is True
    assert empty_and_backlog.addition_backlog_classes == frozenset({AssetClass.A_SHARE})


def test_new_cs_and_rename_are_dated_on_first_run_despite_4000_etf_backlog() -> None:
    etf_tickers = [f"E{i:04d}" for i in range(4000)]
    directory: dict[str, USEquityDirectoryEntry] = {
        t: USEquityDirectoryEntry(t, f"{t} ETF", "P", True, False) for t in etf_tickers
    }
    directory["ZZIPO"] = USEquityDirectoryEntry("ZZIPO", "Brand New IPO Inc", "Q", False, False)
    directory["ZZMETA"] = USEquityDirectoryEntry("ZZMETA", "Renamed Co Inc", "Q", False, False)

    active_ref: dict[str, USEquityReferenceTicker] = {
        t: USEquityReferenceTicker(t, f"{t} ETF", "ARCX", "ETF", True, None) for t in etf_tickers
    }
    active_ref["ZZIPO"] = USEquityReferenceTicker(
        "ZZIPO", "Brand New IPO Inc", "XNAS", "CS", True, None
    )
    active_ref["ZZMETA"] = USEquityReferenceTicker(
        "ZZMETA", "Renamed Co Inc", "XNAS", "CS", True, None
    )

    class _BacklogSession:
        def __init__(self) -> None:
            self.detail_tickers: list[str] = []

        def get(self, url: str, **_: object) -> _StubResponse:
            if url.endswith("/events"):
                ticker = url.rsplit("/", 2)[-2]
                if ticker == "ZZMETA":
                    return _StubResponse(
                        200,
                        {
                            "results": {
                                "events": [
                                    {"date": "2012-05-18", "ticker_change": {"ticker": "FB"}},
                                    {"date": "2022-06-09", "ticker_change": {"ticker": "ZZMETA"}},
                                ]
                            }
                        },
                    )
                return _StubResponse(200, {"results": {"events": []}})
            ticker = url.rsplit("/", 1)[-1]
            self.detail_tickers.append(ticker)
            if ticker == "ZZIPO":
                return _StubResponse(200, {"results": {"list_date": "2026-12-20"}})
            return _StubResponse(200, {"results": {}})

    session = _BacklogSession()
    pacer, _ = _fake_polygon_pacer()
    enriched = _enrich_missing_us_listing_dates(
        cast(requests.Session, session),
        "test-key",
        _DetailEnrichmentContext(
            directory=directory,
            active_reference=active_ref,
            existing_us_tickers=frozenset({"FB"}),
            as_of=_AS_OF,
            tiingo_start_dates={"ZZMETA": dt.date(2012, 5, 18), "E0000": dt.date(2015, 1, 2)},
            max_detail_lookups=50,
        ),
        pacer=pacer,
    )

    # Both the brand-new CS IPO and renamed stock are dated on the first run.
    assert enriched["ZZIPO"].listing_date == dt.date(2026, 12, 20)
    assert enriched["ZZMETA"].listing_date == dt.date(2022, 6, 9)
    assert enriched["ZZMETA"].renamed_from == "FB"
    # Remaining 48 slots advance the ETF backlog independently within the 50-lookup cap.
    assert len(session.detail_tickers) == 50
    assert set(session.detail_tickers[:2]) == {"ZZIPO", "ZZMETA"}
    assert all(t.startswith("E") for t in session.detail_tickers[2:])


def test_etf_floor_prevents_starvation_when_over_50_unresolved_non_etfs_persist() -> None:
    unresolved_non_etfs = [f"CS{i:03d}" for i in range(60)]
    etf_tickers = [f"ETF{i:03d}" for i in range(25)]
    directory: dict[str, USEquityDirectoryEntry] = {
        **{
            t: USEquityDirectoryEntry(t, f"{t} Corp", "Q", False, False)
            for t in unresolved_non_etfs
        },
        **{t: USEquityDirectoryEntry(t, f"{t} ETF", "P", True, False) for t in etf_tickers},
    }
    active_ref: dict[str, USEquityReferenceTicker] = {
        **{
            t: USEquityReferenceTicker(t, f"{t} Corp", "XNAS", "CS", True, None)
            for t in unresolved_non_etfs
        },
        **{
            t: USEquityReferenceTicker(t, f"{t} ETF", "ARCX", "ETF", True, None)
            for t in etf_tickers
        },
    }

    class _Session:
        def __init__(self) -> None:
            self.detail_tickers: list[str] = []

        def get(self, url: str, **_: object) -> _StubResponse:
            if url.endswith("/events"):
                return _StubResponse(200, {"results": {"events": []}})
            ticker = url.rsplit("/", 1)[-1]
            self.detail_tickers.append(ticker)
            if ticker.startswith("ETF"):
                return _StubResponse(200, {"results": {"list_date": "2020-01-02"}})
            return _StubResponse(200, {"results": {}})

    dated_etfs: set[str] = set()
    visited_non_etfs: set[str] = set()
    for day_offset in range(5):
        session = _Session()
        pacer, _ = _fake_polygon_pacer()
        enriched = _enrich_missing_us_listing_dates(
            cast(requests.Session, session),
            "test-key",
            _DetailEnrichmentContext(
                directory=directory,
                active_reference=active_ref,
                existing_us_tickers=frozenset(),
                as_of=_AS_OF + dt.timedelta(days=day_offset),
                max_detail_lookups=50,
            ),
            pacer=pacer,
        )
        assert len(session.detail_tickers) == 50
        day_non_etfs = [t for t in session.detail_tickers if t.startswith("CS")]
        day_etfs = [t for t in session.detail_tickers if t.startswith("ETF")]
        assert len(day_non_etfs) == 45
        assert len(day_etfs) == 5
        visited_non_etfs.update(day_non_etfs)
        dated_etfs.update(t for t in day_etfs if enriched[t].listing_date == dt.date(2020, 1, 2))

    # Every unresolved non-ETF rotates through and all 25 ETFs are dated over 5 days.
    assert visited_non_etfs == set(unresolved_non_etfs)
    assert dated_etfs == set(etf_tickers)


def test_ashare_sync_plans_non_csi300_exchange_listings_and_enforces_addition_breaker() -> None:
    snapshot = AShareAuthoritySnapshot(
        csi300_constituents=(
            AShareCsiConstituent("600519", "600519.SH", "贵州茅台", "SH", dt.date(2001, 8, 27)),
        ),
        exchange_listings=(
            AShareCsiConstituent("600519", "600519.SH", "贵州茅台", "SH", dt.date(2001, 8, 27)),
            AShareCsiConstituent("000006", "000006.SZ", "深振业A", "SZ", dt.date(1992, 4, 27)),
            AShareCsiConstituent("600999", "600999.SH", "招商证券", "SH", dt.date(2009, 11, 17)),
        ),
        delisting_evidence=(),
        exchange_directory_count=5100,
    )
    existing = [_ashare_inst("600519")]

    plan = plan_daily_catalog_sync(existing, DailySyncInputs(a_share=snapshot), as_of=_AS_OF)

    assert not plan.circuit_breaker_tripped
    assert [(a.instrument_id, a.fetch_symbol, a.name, a.listing_date) for a in plan.additions] == [
        ("000006", "000006.SZ", "深振业A", dt.date(1992, 4, 27)),
        ("600999", "600999.SH", "招商证券", dt.date(2009, 11, 17)),
    ]

    tripped = plan_daily_catalog_sync(
        existing,
        DailySyncInputs(a_share=snapshot),
        as_of=_AS_OF,
        options=CatalogSyncOptions(thresholds=CircuitBreakerThresholds(max_ashare_additions=1)),
    )
    assert tripped.circuit_breaker_tripped
    assert any(
        a.kind is CatalogSyncAnomalyKind.CIRCUIT_BREAKER_TRIPPED
        and a.asset_class is AssetClass.A_SHARE
        for a in tripped.anomalies
    )


def test_fetch_ashare_authority_snapshot_populates_sse_and_szse_exchange_listings() -> None:
    csi_df = pd.DataFrame(
        {
            "c0": ["20261223"],
            "c1": ["000300"],
            "c2": ["CSI 300"],
            "c3": ["CSI 300"],
            "c4": ["600519"],
            "c5": ["贵州茅台"],
            "c6": ["Kweichow Moutai"],
            "c7": ["上海证券交易所"],
        }
    )
    szse_listed = pd.DataFrame(
        {
            "A股代码": ["000006", "000099"],
            "A股简称": ["深振业A", "已退市股"],
            "A股上市日期": ["1992-04-27", "1995-01-01"],
        }
    )
    szse_delisted = pd.DataFrame({"证券代码": ["000099"], "终止上市日期": ["2024-05-01"]})
    stub = _StubSession(
        [
            _StubResponse(200, content=_xlsx_bytes(csi_df)),
            _StubResponse(
                200,
                {
                    "result": [
                        {
                            "A_STOCK_CODE": "600519",
                            "SECURITY_ABBR_A": "贵州茅台",
                            "LIST_DATE": "2001-08-27",
                        },
                        {
                            "A_STOCK_CODE": "603000",
                            "COMPANY_ABBR": "人民网",
                            "LIST_DATE": "2012-04-27",
                        },
                    ]
                },
            ),
            _StubResponse(200, {"result": []}),
            _StubResponse(200, {"result": []}),
            _StubResponse(200, content=_xlsx_bytes(szse_listed)),
            _StubResponse(200, content=_xlsx_bytes(szse_delisted)),
        ]
    )

    snapshot = fetch_ashare_authority_snapshot([], session=cast(requests.Session, stub))

    by_symbol = {entry.symbol: entry for entry in snapshot.exchange_listings}
    assert set(by_symbol) == {"000006", "600519", "603000"}
    assert by_symbol["000006"] == AShareCsiConstituent(
        "000006", "000006.SZ", "深振业A", "SZ", dt.date(1992, 4, 27)
    )
    assert by_symbol["603000"] == AShareCsiConstituent(
        "603000", "603000.SH", "人民网", "SH", dt.date(2012, 4, 27)
    )


def test_parse_okx_instruments_payload_excludes_non_crypto_swaps_but_keeps_live_ids() -> None:
    rows = [
        {
            "instId": "BTC-USDT-SWAP",
            "instType": "SWAP",
            "settleCcy": "USDT",
            "instCategory": OKX_INST_CATEGORY_CRYPTO,
            "state": "live",
            "listTime": "1573718400000",
            "ctVal": "0.01",
        },
        {
            "instId": "MISSINGCAT-USDT-SWAP",
            "instType": "SWAP",
            "settleCcy": "USDT",
            "state": "live",
            "listTime": "1764547200000",
            "ctVal": "1",
        },
        {
            "instId": "ABBV-USDT-SWAP",
            "instType": "SWAP",
            "settleCcy": "USDT",
            "instCategory": OKX_INST_CATEGORY_EQUITY,
            "state": "live",
            "listTime": "1792627200000",
            "ctVal": "1",
        },
        {
            "instId": "AMDL-USDT-SWAP",
            "instType": "SWAP",
            "settleCcy": "USDT",
            "instCategory": OKX_INST_CATEGORY_EQUITY,
            "state": "live",
            "listTime": "1795478400000",
            "ctVal": "1",
        },
        {
            "instId": "JPM-USDT-SWAP",
            "instType": "SWAP",
            "settleCcy": "USDT",
            "state": "live",
            "listTime": "1792108800000",
            "ctVal": "1",
        },
        {
            "instId": "LGELECTRONICS-USDT-SWAP",
            "instType": "SWAP",
            "settleCcy": "USDT",
            "instCategory": OKX_INST_CATEGORY_CRYPTO,
            "state": "live",
            "listTime": "1789516800000",
            "ctVal": "1",
        },
        {
            "instId": "FUTURESTOCK-USDT-SWAP",
            "instType": "SWAP",
            "settleCcy": "USDT",
            "instCategory": OKX_INST_CATEGORY_EQUITY,
            "state": "live",
            "listTime": "1798000000000",
            "ctVal": "1",
        },
        {
            "instId": "H100-USDT-SWAP",
            "instType": "SWAP",
            "settleCcy": "USDT",
            "instCategory": OKX_INST_CATEGORY_COMMODITY,
            "state": "live",
            "listTime": "1790899200000",
            "ctVal": "1",
        },
        {
            "instId": "CL-USDT-SWAP",
            "instType": "SWAP",
            "settleCcy": "USDT",
            "state": "live",
            "listTime": "1772582400000",
            "ctVal": "1",
        },
        {
            "instId": "FUTURECOMM-USDT-SWAP",
            "instType": "SWAP",
            "settleCcy": "USDT",
            "instCategory": OKX_INST_CATEGORY_COMMODITY,
            "state": "live",
            "listTime": "1798000000000",
            "ctVal": "1",
        },
        {
            "instId": "FXPAIR-USDT-SWAP",
            "instType": "SWAP",
            "settleCcy": "USDT",
            "instCategory": "5",
            "state": "live",
            "listTime": "1798000000000",
            "ctVal": "1",
        },
        {
            "instId": "XSPCX-USDT",
            "instType": "SPOT",
            "instCategory": OKX_INST_CATEGORY_EQUITY,
            "state": "live",
        },
    ]

    swaps, live_ids = parse_okx_instruments_payload(rows)

    assert set(swaps) == {"BTC"}
    assert swaps["BTC"].asset_class is AssetClass.CRYPTO_PERP
    assert live_ids == frozenset(row["instId"] for row in rows)


def test_plan_crypto_additions_skips_non_crypto_asset_classes_and_excluded_symbols() -> None:
    wired_all = (
        frozenset(OKX_CONTRACT_SIZE_BY_SYMBOL) & frozenset(BASE_UNIT_CUTOVER_BY_SYMBOL)
    ) | frozenset({"WIREDNEW"})

    assert {"BAC", "MCD", "AMDL", "H100"} <= wired_all
    assert okx_catalog_symbol("BAC") == "BAC-OKX"
    assert okx_catalog_symbol("MCD") == "MCD-OKX"
    assert okx_catalog_symbol("AMDL") == "AMDL"

    direct_snapshot = CryptoAuthoritySnapshot(
        authority_row_counts={CryptoVenueId.OKX.value: 558},
        retirement_evidence=(),
        live_crypto_swaps=(
            CryptoNewSwapCandidate(
                "WIREDNEW",
                "WIREDNEW-USDT-SWAP",
                CryptoVenueId.OKX.value,
                dt.date(2026, 12, 1),
                1.0,
            ),
            CryptoNewSwapCandidate(
                "MCD",
                "MCD-USDT-SWAP",
                CryptoVenueId.OKX.value,
                dt.date(2026, 10, 22),
                1.0,
                asset_class=AssetClass.TOKENIZED_EQUITY,
            ),
            CryptoNewSwapCandidate(
                "AMDL",
                "AMDL-USDT-SWAP",
                CryptoVenueId.OKX.value,
                dt.date(2026, 11, 24),
                1.0,
            ),
            CryptoNewSwapCandidate(
                "BAC",
                "BAC-USDT-SWAP",
                CryptoVenueId.OKX.value,
                dt.date(2026, 10, 27),
                1.0,
            ),
            CryptoNewSwapCandidate(
                "H100",
                "H100-USDT-SWAP",
                CryptoVenueId.OKX.value,
                dt.date(2026, 10, 2),
                1.0,
                asset_class=AssetClass.COMMODITY_PERP,
            ),
            CryptoNewSwapCandidate(
                "CL",
                "CL-USDT-SWAP",
                CryptoVenueId.OKX.value,
                dt.date(2026, 3, 4),
                1.0,
            ),
        ),
    )

    direct_plan = plan_daily_catalog_sync(
        [],
        DailySyncInputs(crypto=direct_snapshot),
        as_of=_AS_OF,
        options=CatalogSyncOptions(
            wired_crypto_swap_symbols=wired_all,
            crypto_canonical_resolver=okx_catalog_symbol,
            excluded_crypto_swap_symbols=frozenset({"AMDL", "BAC-OKX", "CL"}),
        ),
    )

    assert [(a.instrument_id, a.asset_class) for a in direct_plan.additions] == [
        ("WIREDNEW", AssetClass.CRYPTO_PERP)
    ]
    assert not direct_plan.anomalies


def test_okx_wire_to_planner_excludes_wired_stock_and_commodity_perps() -> None:
    wired_all = frozenset(OKX_CONTRACT_SIZE_BY_SYMBOL) & frozenset(BASE_UNIT_CUTOVER_BY_SYMBOL)
    excluded_seed_coins = frozenset(
        entry.symbol.upper()
        for entry in load_okx_tokenized_equity_seed()
        if entry.inst_type == "SWAP"
    ) | frozenset(entry.symbol.upper() for entry in load_okx_commodity_seed())

    wire_swaps, live_ids = parse_okx_instruments_payload(
        [
            {
                "instId": "BTC-USDT-SWAP",
                "instType": "SWAP",
                "settleCcy": "USDT",
                "instCategory": OKX_INST_CATEGORY_CRYPTO,
                "state": "live",
                "listTime": "1573718400000",
                "ctVal": "0.01",
            },
            {
                "instId": "BAC-USDT-SWAP",
                "instType": "SWAP",
                "settleCcy": "USDT",
                "instCategory": OKX_INST_CATEGORY_EQUITY,
                "state": "live",
                "listTime": "1793059200000",
                "ctVal": "1",
            },
            {
                "instId": "AMDL-USDT-SWAP",
                "instType": "SWAP",
                "settleCcy": "USDT",
                "instCategory": OKX_INST_CATEGORY_EQUITY,
                "state": "live",
                "listTime": "1795478400000",
                "ctVal": "1",
            },
            {
                "instId": "H100-USDT-SWAP",
                "instType": "SWAP",
                "settleCcy": "USDT",
                "instCategory": OKX_INST_CATEGORY_COMMODITY,
                "state": "live",
                "listTime": "1790899200000",
                "ctVal": "1",
            },
        ]
    )
    assert {"BAC-USDT-SWAP", "AMDL-USDT-SWAP", "H100-USDT-SWAP"} <= live_ids
    e2e_plan = plan_daily_catalog_sync(
        [],
        DailySyncInputs(
            crypto=CryptoAuthoritySnapshot(
                authority_row_counts={CryptoVenueId.OKX.value: len(live_ids)},
                retirement_evidence=(),
                live_crypto_swaps=tuple(wire_swaps.values()),
            )
        ),
        as_of=_AS_OF,
        options=CatalogSyncOptions(
            wired_crypto_swap_symbols=wired_all,
            crypto_canonical_resolver=okx_catalog_symbol,
            excluded_crypto_swap_symbols=excluded_seed_coins,
        ),
    )

    assert [(a.instrument_id, a.asset_class) for a in e2e_plan.additions] == [
        ("BTC", AssetClass.CRYPTO_PERP)
    ]
    assert not e2e_plan.anomalies
