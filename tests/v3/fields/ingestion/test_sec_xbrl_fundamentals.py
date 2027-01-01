"""Unit and regression tests for SEC XBRL 17-field fundamental extraction and store.

Covers all real-filing traps documented in the standard company analysis build spec:
- Stock splits (single and chained, TTM across split boundaries, unit-scale bug rejection,
  and unverified-discontinuity refusal).
- Changing and stopping tags (ordered fallbacks, KO total-liabilities identity, debt without
  double counting, and maximum-age snapshot guard).
- Non-December fiscal year ends (period end always preserved alongside filing/acceptance date).
- Class-share ticker resolution (BRK.B -> BRK-B) and dual-class partial availability.
- Standalone ``build_company_fundamentals`` build and Parquet persistence with issuer SIC metadata.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
import requests

from rivus.adapters.local.storage.local_backend import LocalStorageBackend
from rivus.adapters.sec.symbol_ledger import FilerWindow, SecSymbolLedger
from rivus.adapters.sec.types import SecCompanyFacts, SecFactEntry
from rivus.adapters.sec.xbrl_client import HttpSecXbrlClient, SecXbrlClient
from rivus.adapters.sec.xbrl_fundamentals import (
    FUNDAMENTAL_FILING_TAG_SPEC,
    FundamentalBuildStatus,
    _eps_confirms_split,
    _snap_split_ratio,
    build_company_fundamentals,
    detect_split_events,
    extract_fundamental_periods,
    filter_fundamental_facts,
)
from rivus.core.market_data.fields.ingestion.sec.fundamentals_metrics import (
    compute_period_metrics,
)
from rivus.core.market_data.fields.ingestion.sec.fundamentals_store import (
    SecFundamentalsStore,
    sec_fundamentals_dir,
)
from rivus.core.market_data.fields.ingestion.sec.types import (
    FUNDAMENTAL_FIELD_NAMES,
    FundamentalPeriodType,
    SecFormType,
    SecFundamentalPeriod,
    SecSplitEvent,
)


def _flow(
    start: str,
    end: str,
    val: float,
    filed: str,
    accn: str | None = None,
) -> SecFactEntry:
    entry: SecFactEntry = {"start": start, "end": end, "val": val, "filed": filed, "form": "10-K"}
    if accn is not None:
        entry["accn"] = accn
    return entry


def _qflow(
    start: str,
    end: str,
    val: float,
    filed: str,
    accn: str | None = None,
) -> SecFactEntry:
    entry: SecFactEntry = {"start": start, "end": end, "val": val, "filed": filed, "form": "10-Q"}
    if accn is not None:
        entry["accn"] = accn
    return entry


def _inst(
    end: str,
    val: float,
    filed: str,
    *,
    form: str = "10-K",
    accn: str | None = None,
) -> SecFactEntry:
    entry: SecFactEntry = {"end": end, "val": val, "filed": filed, "form": form}
    if accn is not None:
        entry["accn"] = accn
    return entry


def _cf(
    us_gaap: dict[str, tuple[str, list[SecFactEntry]]],
    cover_shares: list[SecFactEntry] | None = None,
) -> SecCompanyFacts:
    body: dict[str, object] = {
        "us-gaap": {tag: {"units": {unit: entries}} for tag, (unit, entries) in us_gaap.items()}
    }
    if cover_shares is not None:
        body["dei"] = {"EntityCommonStockSharesOutstanding": {"units": {"shares": cover_shares}}}
    return cast(SecCompanyFacts, {"facts": body})


def _utc(iso: str) -> datetime:
    return datetime.fromisoformat(iso).replace(tzinfo=timezone.utc)


def test_all_17_fields_extracted_with_non_december_period_end_and_pit_roundtrip(
    tmp_path: Path,
) -> None:
    """Non-December FY (Apple Sept 26) extracts all 17 fields cleanly with exact period_end."""
    accn = "0000320193-26-000026"
    accepted = {accn: _utc("2026-11-03T13:05:15")}
    companyfacts = _cf(
        {
            "RevenueFromContractWithCustomerExcludingAssessedTax": (
                "USD",
                [_flow("2025-09-28", "2026-09-26", 478_834e6, "2026-11-03", accn=accn)],
            ),
            "OperatingIncomeLoss": (
                "USD",
                [_flow("2025-09-28", "2026-09-26", 158_063e6, "2026-11-03", accn=accn)],
            ),
            "NetIncomeLoss": (
                "USD",
                [_flow("2025-09-28", "2026-09-26", 132_175e6, "2026-11-03", accn=accn)],
            ),
            "EarningsPerShareDiluted": (
                "USD/shares",
                [_flow("2025-09-28", "2026-09-26", 8.98, "2026-11-03", accn=accn)],
            ),
            "WeightedAverageNumberOfDilutedSharesOutstanding": (
                "shares",
                [_flow("2025-09-28", "2026-09-26", 14_720_306_000.0, "2026-11-03", accn=accn)],
            ),
            "InterestExpense": (
                "USD",
                [_flow("2025-09-28", "2026-09-26", 3_100e6, "2026-11-03", accn=accn)],
            ),
            "NetCashProvidedByUsedInOperatingActivities": (
                "USD",
                [_flow("2025-09-28", "2026-09-26", 145_097e6, "2026-11-03", accn=accn)],
            ),
            "PaymentsToAcquirePropertyPlantAndEquipment": (
                "USD",
                [_flow("2025-09-28", "2026-09-26", 9_041e6, "2026-11-03", accn=accn)],
            ),
            "AssetsCurrent": ("USD", [_inst("2026-09-26", 173_857e6, "2026-11-03", accn=accn)]),
            "Assets": ("USD", [_inst("2026-09-26", 404_548e6, "2026-11-03", accn=accn)]),
            "LiabilitiesCurrent": (
                "USD",
                [_inst("2026-09-26", 169_915e6, "2026-11-03", accn=accn)],
            ),
            "Liabilities": ("USD", [_inst("2026-09-26", 292_455e6, "2026-11-03", accn=accn)]),
            "CommercialPaper": ("USD", [_inst("2026-09-26", 1_997e6, "2026-11-03", accn=accn)]),
            "LongTermDebtCurrent": (
                "USD",
                [_inst("2026-09-26", 9_906e6, "2026-11-03", accn=accn)],
            ),
            "LongTermDebtNoncurrent": (
                "USD",
                [_inst("2026-09-26", 68_208e6, "2026-11-03", accn=accn)],
            ),
            "LongTermDebt": ("USD", [_inst("2026-09-26", 78_114e6, "2026-11-03", accn=accn)]),
            "CashAndCashEquivalentsAtCarryingValue": (
                "USD",
                [_inst("2026-09-26", 36_305e6, "2026-11-03", accn=accn)],
            ),
            "MarketableSecuritiesCurrent": (
                "USD",
                [_inst("2026-09-26", 20_417e6, "2026-11-03", accn=accn)],
            ),
            "StockholdersEquity": (
                "USD",
                [_inst("2026-09-26", 112_093e6, "2026-11-03", accn=accn)],
            ),
            "CommonStockDividendsPerShareDeclared": (
                "USD/shares",
                [_flow("2025-09-28", "2026-09-26", 1.06, "2026-11-03", accn=accn)],
            ),
        },
        cover_shares=[_inst("2026-10-23", 14_532_182_000.0, "2026-11-03", accn=accn)],
    )

    facts = filter_fundamental_facts(companyfacts)
    periods, splits = extract_fundamental_periods(
        facts, "us_equity:AAPL", date(2025, 1, 1), date(2026, 12, 31), accepted
    )
    assert splits == ()

    store = SecFundamentalsStore(tmp_path / "sec_fundamentals")
    store.write("us_equity:AAPL", periods, splits)

    # Strict PIT: invisible one second before acceptanceDateTime.
    assert store.read_periods("AAPL", as_of=_utc("2026-11-03T13:05:14")) == ()
    assert store.latest_snapshot("AAPL", as_of=_utc("2026-11-03T13:05:14")) is None

    # Visible at acceptanceDateTime; all 17 fields match without double-counting LT debt.
    annual = store.read_periods(
        "AAPL", period_type=FundamentalPeriodType.ANNUAL, as_of=_utc("2026-11-03T13:05:15")
    )
    assert len(annual) == 1
    row = annual[0]
    assert row.fiscal_period_end == date(2026, 9, 26)
    assert row.filing_date == date(2026, 11, 3)
    assert row.accepted_at == _utc("2026-11-03T13:05:15")
    assert row.revenue == pytest.approx(478_834e6)
    assert row.operating_profit == pytest.approx(158_063e6)
    assert row.net_profit == pytest.approx(132_175e6)
    assert row.diluted_eps == pytest.approx(8.98)
    assert row.diluted_shares == pytest.approx(14_720_306_000.0)
    assert row.interest_cost == pytest.approx(3_100e6)
    assert row.operating_cash_flow == pytest.approx(145_097e6)
    assert row.capital_spending == pytest.approx(9_041e6)
    assert row.current_assets == pytest.approx(173_857e6)
    assert row.total_assets == pytest.approx(404_548e6)
    assert row.current_liabilities == pytest.approx(169_915e6)
    assert row.total_liabilities == pytest.approx(292_455e6)
    assert row.short_term_debt == pytest.approx(11_903e6)
    assert row.long_term_debt == pytest.approx(68_208e6)
    assert row.cash_and_short_term_investments == pytest.approx(56_722e6)
    assert row.equity == pytest.approx(112_093e6)
    assert row.dividends_per_share == pytest.approx(1.06)


def test_chained_splits_adjust_pit_without_lookahead_and_bridge_ttm(tmp_path: Path) -> None:
    """Chained NVDA-style 4x (2021) + 10x (2024) splits adjust EPS/shares/dividends PIT."""
    # FY21 10-K (pre-4x, pre-10x), FY22 10-K (post-4x, pre-10x), FY24 10-K (post-4x, pre-10x),
    # Q2 FY25 10-Q (post-10x), FY25 10-K (post-10x).
    acc = {
        "k21": _utc("2021-02-26T21:00:00"),
        "k22": _utc("2022-03-18T21:00:00"),
        "q2_24": _utc("2023-08-28T21:00:00"),
        "k24": _utc("2024-02-21T21:00:00"),
        "q2_25": _utc("2024-08-28T21:00:00"),
        "k25": _utc("2025-02-26T21:00:00"),
    }
    companyfacts = _cf(
        {
            "Revenues": (
                "USD",
                [
                    _flow("2020-01-27", "2021-01-31", 16_675e6, "2021-02-26", accn="k21"),
                    _flow("2021-02-01", "2022-01-30", 26_914e6, "2022-03-18", accn="k22"),
                    _qflow("2023-01-30", "2023-07-30", 20_699e6, "2023-08-28", accn="q2_24"),
                    _flow("2023-01-30", "2024-01-28", 60_922e6, "2024-02-21", accn="k24"),
                    _qflow("2023-01-30", "2023-07-30", 20_699e6, "2024-08-28", accn="q2_25"),
                    _qflow("2024-01-29", "2024-07-28", 56_084e6, "2024-08-28", accn="q2_25"),
                    _flow("2024-01-29", "2025-01-26", 130_497e6, "2025-02-26", accn="k25"),
                ],
            ),
            "NetIncomeLoss": (
                "USD",
                [
                    _flow("2020-01-27", "2021-01-31", 4_332e6, "2021-02-26", accn="k21"),
                    _flow("2021-02-01", "2022-01-30", 9_752e6, "2022-03-18", accn="k22"),
                    _qflow("2023-01-30", "2023-07-30", 8_232e6, "2023-08-28", accn="q2_24"),
                    _flow("2023-01-30", "2024-01-28", 29_760e6, "2024-02-21", accn="k24"),
                    _qflow("2023-01-30", "2023-07-30", 8_232e6, "2024-08-28", accn="q2_25"),
                    _qflow("2024-01-29", "2024-07-28", 31_480e6, "2024-08-28", accn="q2_25"),
                    _flow("2024-01-29", "2025-01-26", 72_880e6, "2025-02-26", accn="k25"),
                ],
            ),
            "WeightedAverageNumberOfDilutedSharesOutstanding": (
                "shares",
                [
                    # FY21 first-filed pre-4x, then restated in FY22 10-K (4x)
                    _flow("2020-01-27", "2021-01-31", 628e6, "2021-02-26", accn="k21"),
                    _flow("2020-01-27", "2021-01-31", 2_510e6, "2022-03-18", accn="k22"),
                    _flow("2021-02-01", "2022-01-30", 2_535e6, "2022-03-18", accn="k22"),
                    # 6M FY24 first-filed pre-10x, restated in Q2 FY25 10-Q (10x)
                    _qflow("2023-01-30", "2023-07-30", 2_495e6, "2023-08-28", accn="q2_24"),
                    _flow("2023-01-30", "2024-01-28", 2_494e6, "2024-02-21", accn="k24"),
                    _qflow("2023-01-30", "2023-07-30", 24_950e6, "2024-08-28", accn="q2_25"),
                    _qflow("2024-01-29", "2024-07-28", 24_860e6, "2024-08-28", accn="q2_25"),
                    _flow("2023-01-30", "2024-01-28", 24_940e6, "2025-02-26", accn="k25"),
                    _flow("2024-01-29", "2025-01-26", 24_804e6, "2025-02-26", accn="k25"),
                ],
            ),
            "EarningsPerShareDiluted": (
                "USD/shares",
                [
                    _flow("2020-01-27", "2021-01-31", 6.90, "2021-02-26", accn="k21"),
                    _flow("2020-01-27", "2021-01-31", 1.73, "2022-03-18", accn="k22"),
                    _flow("2021-02-01", "2022-01-30", 3.85, "2022-03-18", accn="k22"),
                    _qflow("2023-01-30", "2023-07-30", 3.30, "2023-08-28", accn="q2_24"),
                    _flow("2023-01-30", "2024-01-28", 11.93, "2024-02-21", accn="k24"),
                    _qflow("2023-01-30", "2023-07-30", 0.33, "2024-08-28", accn="q2_25"),
                    _qflow("2024-01-29", "2024-07-28", 1.27, "2024-08-28", accn="q2_25"),
                    _flow("2023-01-30", "2024-01-28", 1.19, "2025-02-26", accn="k25"),
                    _flow("2024-01-29", "2025-01-26", 2.94, "2025-02-26", accn="k25"),
                ],
            ),
            "CommonStockDividendsPerShareDeclared": (
                "USD/shares",
                [
                    _flow("2020-01-27", "2021-01-31", 0.64, "2021-02-26", accn="k21"),
                    _flow("2021-02-01", "2022-01-30", 0.16, "2022-03-18", accn="k22"),
                    _qflow("2023-01-30", "2023-07-30", 0.08, "2023-08-28", accn="q2_24"),
                    _flow("2023-01-30", "2024-01-28", 0.16, "2024-02-21", accn="k24"),
                    _qflow("2023-01-30", "2023-07-30", 0.008, "2024-08-28", accn="q2_25"),
                    _qflow("2024-01-29", "2024-07-28", 0.014, "2024-08-28", accn="q2_25"),
                    _flow("2024-01-29", "2025-01-26", 0.034, "2025-02-26", accn="k25"),
                ],
            ),
        }
    )

    facts = filter_fundamental_facts(companyfacts)
    periods, splits = extract_fundamental_periods(
        facts, "NVDA", date(2020, 1, 1), date(2026, 1, 1), acc
    )
    assert [(s.split_filing_date, s.ratio) for s in splits] == [
        (date(2022, 3, 18), 4.0),
        (date(2024, 8, 28), 10.0),
    ]

    store = SecFundamentalsStore(tmp_path / "sec_fundamentals")
    store.write("NVDA", periods, splits)

    # As of 2024-03-01 (AFTER 4x split, BEFORE 10x split): FY21 adjusted 4x, FY24 unadjusted 1x.
    pre_10x = store.read_periods(
        "NVDA", period_type=FundamentalPeriodType.ANNUAL, as_of=_utc("2024-03-01T00:00:00")
    )
    by_end_pre = {p.fiscal_period_end: p for p in pre_10x}
    assert by_end_pre[date(2021, 1, 31)].split_factor == pytest.approx(4.0)
    assert by_end_pre[date(2021, 1, 31)].diluted_eps == pytest.approx(6.90 / 4.0)
    assert by_end_pre[date(2021, 1, 31)].dividends_per_share == pytest.approx(0.16)
    assert by_end_pre[date(2024, 1, 28)].split_factor == pytest.approx(1.0)
    assert by_end_pre[date(2024, 1, 28)].diluted_eps == pytest.approx(11.93)

    # As of 2025-03-01 (AFTER both splits): FY21 adjusted 40x, FY22/FY24 adjusted 10x, FY25 1x.
    post_all = store.read_periods(
        "NVDA", period_type=FundamentalPeriodType.ANNUAL, as_of=_utc("2025-03-01T00:00:00")
    )
    by_end = {p.fiscal_period_end: p for p in post_all}
    assert by_end[date(2021, 1, 31)].split_factor == pytest.approx(40.0)
    assert by_end[date(2021, 1, 31)].diluted_eps == pytest.approx(6.90 / 40.0)
    assert by_end[date(2021, 1, 31)].diluted_shares == pytest.approx(628e6 * 40.0)
    assert by_end[date(2021, 1, 31)].dividends_per_share == pytest.approx(0.016)
    assert by_end[date(2022, 1, 30)].split_factor == pytest.approx(10.0)
    assert by_end[date(2022, 1, 30)].diluted_eps == pytest.approx(0.385)
    assert by_end[date(2024, 1, 28)].diluted_eps == pytest.approx(1.193)
    assert by_end[date(2025, 1, 26)].diluted_eps == pytest.approx(2.94)

    # TTM at Q2 FY25 (right after 10x split) bridges pre-split FY24 10-K onto post-split basis.
    ttm = store.read_periods(
        "NVDA", period_type=FundamentalPeriodType.TTM, as_of=_utc("2024-09-01T00:00:00")
    )
    q2_25 = next(p for p in ttm if p.fiscal_period_end == date(2024, 7, 28))
    assert q2_25.diluted_eps == pytest.approx(1.27 + 1.193 - 0.33, rel=1e-4)
    assert q2_25.dividends_per_share == pytest.approx(0.014 + 0.016 - 0.008, rel=1e-4)


def test_unit_scale_share_bug_ignored_and_unverified_split_refused(tmp_path: Path) -> None:
    """1,000,000x XBRL unit bugs never trigger false splits; unverified jumps null per-share."""
    # 1) KO-style 1,000,000x unit-scale mistake in one filing is rejected against cover shares.
    bug_cf = _cf(
        {
            "NetIncomeLoss": (
                "USD",
                [_flow("2017-01-01", "2017-12-31", 6_000e6, "2018-02-23", accn="a1")],
            ),
            "WeightedAverageNumberOfDilutedSharesOutstanding": (
                "shares",
                [
                    _flow("2017-01-01", "2017-12-31", 4_300.0, "2018-02-23", accn="a1"),
                    _flow("2017-01-01", "2017-12-31", 4_300_000_000.0, "2019-02-21", accn="a2"),
                ],
            ),
        },
        cover_shares=[
            _inst("2018-02-20", 4_250_000_000.0, "2018-02-23", accn="a1"),
            _inst("2019-02-18", 4_260_000_000.0, "2019-02-21", accn="a2"),
        ],
    )
    assert detect_split_events(filter_fundamental_facts(bug_cf)) == ()

    # 2) Unexplained 5x jump with NO comparative restatement -> pre-jump per-share fields cleared.
    unverified_cf = _cf(
        {
            "NetIncomeLoss": (
                "USD",
                [
                    _flow("2021-01-01", "2021-12-31", 1_000e6, "2022-02-15", accn="k21"),
                    _flow("2022-01-01", "2022-12-31", 1_200e6, "2023-02-15", accn="k22"),
                ],
            ),
            "WeightedAverageNumberOfDilutedSharesOutstanding": (
                "shares",
                [
                    _flow("2021-01-01", "2021-12-31", 100e6, "2022-02-15", accn="k21"),
                    _flow("2022-01-01", "2022-12-31", 500e6, "2023-02-15", accn="k22"),
                ],
            ),
            "EarningsPerShareDiluted": (
                "USD/shares",
                [
                    _flow("2021-01-01", "2021-12-31", 10.0, "2022-02-15", accn="k21"),
                    _flow("2022-01-01", "2022-12-31", 2.4, "2023-02-15", accn="k22"),
                ],
            ),
        }
    )
    facts = filter_fundamental_facts(unverified_cf)
    periods, splits = extract_fundamental_periods(facts, "JUMP", date(2020, 1, 1), date(2024, 1, 1))
    assert splits == ()
    store = SecFundamentalsStore(tmp_path / "sec_fundamentals")
    store.write("JUMP", periods, splits)
    annual = store.read_periods("JUMP", period_type=FundamentalPeriodType.ANNUAL)
    by_end = {p.fiscal_period_end: p for p in annual}
    assert by_end[date(2021, 12, 31)].split_basis_verified is False
    assert by_end[date(2021, 12, 31)].diluted_eps is None
    assert by_end[date(2021, 12, 31)].diluted_shares is None
    assert by_end[date(2021, 12, 31)].net_profit == pytest.approx(1_000e6)
    assert by_end[date(2022, 12, 31)].split_basis_verified is True
    assert by_end[date(2022, 12, 31)].diluted_eps == pytest.approx(2.4)


def test_changing_and_stopping_tags_fallbacks_and_max_age_guard(tmp_path: Path) -> None:
    """AAPL stopped interest (max-age guard), KO liabilities identity, debt & capex fallbacks."""
    # 1) AAPL-style stopped interest tag in FY23 + later FY25 filing -> snapshot must return None.
    stopped_cf = _cf(
        {
            "Revenues": (
                "USD",
                [
                    _flow("2022-09-25", "2023-09-30", 383_285e6, "2023-11-03", accn="k23"),
                    _flow("2024-09-29", "2025-09-27", 416_161e6, "2025-10-31", accn="k25"),
                ],
            ),
            "InterestExpense": (
                "USD",
                [_flow("2022-09-25", "2023-09-30", 3_933e6, "2023-11-03", accn="k23")],
            ),
            "PaymentsToAcquirePropertyPlantAndEquipment": (
                "USD",
                [_flow("2022-09-25", "2023-09-30", 10_959e6, "2023-11-03", accn="k23")],
            ),
            "PaymentsToAcquireProductiveAssets": (
                "USD",
                [_flow("2024-09-29", "2025-09-27", 8_500e6, "2025-10-31", accn="k25")],
            ),
            "LongTermDebtNoncurrent": (
                "USD",
                [_inst("2023-09-30", 95_281e6, "2023-11-03", accn="k23")],
            ),
            "LongTermDebtAndCapitalLeaseObligations": (
                "USD",
                [_inst("2025-09-27", 78_330e6, "2025-10-31", accn="k25")],
            ),
        }
    )
    facts = filter_fundamental_facts(stopped_cf)
    periods, splits = extract_fundamental_periods(facts, "TAG", date(2022, 1, 1), date(2026, 1, 1))
    store = SecFundamentalsStore(tmp_path / "sec_fundamentals")
    store.write("TAG", periods, splits)
    snap = store.latest_snapshot("TAG", max_age_days=400)
    assert snap is not None
    assert snap.fiscal_period_end == date(2025, 9, 27)
    assert snap.period.interest_cost is None
    assert "interest_cost" not in snap.field_period_ends
    assert snap.period.capital_spending == pytest.approx(8_500e6)
    assert snap.period.long_term_debt == pytest.approx(78_330e6)

    # 2) KO-style balance sheet with NO Liabilities tag + dividends via CashPaid fallback,
    #    10-Q NotesAndLoansPayable short-term debt, and pre-ASC-606 SalesRevenueGoodsNet fallback.
    ko_cf = _cf(
        {
            "SalesRevenueGoodsNet": (
                "USD",
                [_flow("2017-01-01", "2017-12-31", 35_410e6, "2018-02-23", accn="k17")],
            ),
            "Revenues": (
                "USD",
                [
                    _flow("2025-01-01", "2025-12-31", 47_000e6, "2026-02-20", accn="k25"),
                    _qflow("2026-07-04", "2026-10-02", 13_380e6, "2026-10-28", accn="q3_26"),
                ],
            ),
            "Assets": (
                "USD",
                [
                    _inst("2025-12-31", 104_816e6, "2026-02-20", accn="k25"),
                    _inst("2026-10-02", 107_950e6, "2026-10-28", form="10-Q", accn="q3_26"),
                ],
            ),
            "LiabilitiesAndStockholdersEquity": (
                "USD",
                [
                    _inst("2025-12-31", 104_816e6, "2026-02-20", accn="k25"),
                    _inst("2026-10-02", 107_950e6, "2026-10-28", form="10-Q", accn="q3_26"),
                ],
            ),
            "LiabilitiesCurrent": (
                "USD",
                [
                    _inst("2025-12-31", 21_281e6, "2026-02-20", accn="k25"),
                    _inst("2026-10-02", 24_209e6, "2026-10-28", form="10-Q", accn="q3_26"),
                ],
            ),
            "StockholdersEquity": (
                "USD",
                [
                    _inst("2025-12-31", 32_169e6, "2026-02-20", accn="k25"),
                    _inst("2026-10-02", 37_372e6, "2026-10-28", form="10-Q", accn="q3_26"),
                ],
            ),
            "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest": (
                "USD",
                [
                    _inst("2025-12-31", 34_275e6, "2026-02-20", accn="k25"),
                    _inst("2026-10-02", 39_533e6, "2026-10-28", form="10-Q", accn="q3_26"),
                ],
            ),
            "CommercialPaper": ("USD", [_inst("2025-12-31", 1_495e6, "2026-02-20", accn="k25")]),
            "OtherShortTermBorrowings": (
                "USD",
                [_inst("2025-12-31", 56e6, "2026-02-20", accn="k25")],
            ),
            "NotesAndLoansPayable": (
                "USD",
                [
                    _inst("2025-12-31", 1_551e6, "2026-02-20", accn="k25"),
                    _inst("2026-10-02", 73e6, "2026-10-28", form="10-Q", accn="q3_26"),
                ],
            ),
            "LongTermDebtAndCapitalLeaseObligationsCurrent": (
                "USD",
                [
                    _inst("2025-12-31", 1_822e6, "2026-02-20", accn="k25"),
                    _inst("2026-10-02", 4_923e6, "2026-10-28", form="10-Q", accn="q3_26"),
                ],
            ),
            "LongTermDebtAndCapitalLeaseObligations": (
                "USD",
                [
                    _inst("2025-12-31", 42_119e6, "2026-02-20", accn="k25"),
                    _inst("2026-10-02", 36_623e6, "2026-10-28", form="10-Q", accn="q3_26"),
                ],
            ),
            "CommonStockDividendsPerShareCashPaid": (
                "USD/shares",
                [_flow("2025-01-01", "2025-12-31", 2.04, "2026-02-20", accn="k25")],
            ),
        }
    )
    ko_periods, _ = extract_fundamental_periods(
        filter_fundamental_facts(ko_cf), "KO", date(2017, 1, 1), date(2026, 12, 31)
    )
    ko_by_annual = {
        p.fiscal_period_end: p for p in ko_periods if p.period_type is FundamentalPeriodType.ANNUAL
    }
    assert ko_by_annual[date(2017, 12, 31)].revenue == pytest.approx(35_410e6)
    ko_annual = ko_by_annual[date(2025, 12, 31)]
    assert ko_annual.total_liabilities == pytest.approx(104_816e6 - 34_275e6)
    assert ko_annual.short_term_debt == pytest.approx(1_495e6 + 56e6 + 1_822e6)
    assert ko_annual.long_term_debt == pytest.approx(42_119e6)
    assert ko_annual.dividends_per_share == pytest.approx(2.04)
    ko_q3 = next(
        p
        for p in ko_periods
        if p.period_type is FundamentalPeriodType.QUARTERLY
        and p.fiscal_period_end == date(2026, 10, 2)
    )
    assert ko_q3.short_term_debt == pytest.approx(73e6 + 4_923e6)

    # Mixed goods+services filing must NOT substitute partial SalesRevenueGoodsNet for total rev.
    mixed_cf = _cf(
        {
            "SalesRevenueGoodsNet": (
                "USD",
                [_flow("2017-01-01", "2017-12-31", 20_000e6, "2018-02-23", accn="m17")],
            ),
            "SalesRevenueServicesNet": (
                "USD",
                [_flow("2017-01-01", "2017-12-31", 10_000e6, "2018-02-23", accn="m17")],
            ),
            "NetIncomeLoss": (
                "USD",
                [_flow("2017-01-01", "2017-12-31", 3_000e6, "2018-02-23", accn="m17")],
            ),
        }
    )
    mixed_periods, _ = extract_fundamental_periods(
        filter_fundamental_facts(mixed_cf), "MIX", date(2017, 1, 1), date(2018, 12, 31)
    )
    mixed_ann = next(p for p in mixed_periods if p.period_type is FundamentalPeriodType.ANNUAL)
    assert mixed_ann.revenue is None

    # 3) Later comparative tag (NVDA FY24 10-K backfilling FY22 capex):
    #    - Strictly PIT before FY24 10-K: FY22 keeps original filing_date and capital_spending=None.
    #    - On/after FY24 10-K: comparative backfill revision exposes capital_spending=976M dated at
    #      the LATER filing date (2024-02-21), never backdated to 2022-03-18.
    late_acc = {
        "k22": _utc("2022-03-18T21:00:00"),
        "k24": _utc("2024-02-21T21:00:00"),
    }
    late_comp_cf = _cf(
        {
            "Revenues": (
                "USD",
                [
                    _flow("2021-02-01", "2022-01-30", 26_914e6, "2022-03-18", accn="k22"),
                    _flow("2023-01-30", "2024-01-28", 60_922e6, "2024-02-21", accn="k24"),
                ],
            ),
            "PaymentsToAcquireProductiveAssets": (
                "USD",
                [
                    # First reported as a comparative inside the FY24 10-K, NOT in FY22 10-K.
                    _flow("2021-02-01", "2022-01-30", 976e6, "2024-02-21", accn="k24"),
                    _flow("2023-01-30", "2024-01-28", 1_069e6, "2024-02-21", accn="k24"),
                ],
            ),
        }
    )
    late_periods, late_splits = extract_fundamental_periods(
        filter_fundamental_facts(late_comp_cf), "NVDA", date(2021, 1, 1), date(2025, 1, 1), late_acc
    )
    store.write("NVDA_COMP", late_periods, late_splits)
    pre_backfill = store.read_periods(
        "NVDA_COMP",
        period_type=FundamentalPeriodType.ANNUAL,
        as_of=_utc("2024-02-21T20:59:59"),
    )
    assert len(pre_backfill) == 1
    assert pre_backfill[0].fiscal_period_end == date(2022, 1, 30)
    assert pre_backfill[0].filing_date == date(2022, 3, 18)
    assert pre_backfill[0].capital_spending is None

    post_backfill = store.read_periods(
        "NVDA_COMP",
        period_type=FundamentalPeriodType.ANNUAL,
        as_of=_utc("2024-02-21T21:00:00"),
    )
    by_end_late = {p.fiscal_period_end: p for p in post_backfill}
    assert by_end_late[date(2022, 1, 30)].filing_date == date(2024, 2, 21)
    assert by_end_late[date(2022, 1, 30)].capital_spending == pytest.approx(976e6)
    assert by_end_late[date(2024, 1, 28)].capital_spending == pytest.approx(1_069e6)


def test_class_share_brk_b_resolution_and_dual_class_extraction(tmp_path: Path) -> None:
    """BRK.B normalizes to BRK-B (CIK 1067983) and extracts company totals with None EPS/shares."""
    payload = {"0": {"cik_str": 1067983, "ticker": "BRK-B", "title": "BERKSHIRE HATHAWAY INC"}}
    session = SimpleNamespace(
        get=lambda url, **_: SimpleNamespace(status_code=200, json=lambda: payload, text="")
    )
    client = HttpSecXbrlClient(
        user_agent="rivus-test ops@rivus-test.io",
        session=cast(requests.Session, session),
        ledger=SecSymbolLedger(LocalStorageBackend(tmp_path / "ledger")),
    )
    assert client.resolve_cik("BRK.B") == 1067983
    assert client.resolve_cik("us_equity:BRK.B") == 1067983
    assert client.resolve_cik("BRK-B") == 1067983
    with pytest.raises(KeyError):
        client.resolve_cik("UNKNOWN.X")

    brk_cf = _cf(
        {
            "Revenues": (
                "USD",
                [_flow("2025-01-01", "2025-12-31", 371_433e6, "2026-03-02", accn="k25")],
            ),
            "NetIncomeLoss": (
                "USD",
                [_flow("2025-01-01", "2025-12-31", 88_995e6, "2026-03-02", accn="k25")],
            ),
            "Assets": ("USD", [_inst("2025-12-31", 1_153_881e6, "2026-03-02", accn="k25")]),
            "Liabilities": ("USD", [_inst("2025-12-31", 504_513e6, "2026-03-02", accn="k25")]),
            "StockholdersEquity": (
                "USD",
                [_inst("2025-12-31", 649_368e6, "2026-03-02", accn="k25")],
            ),
        }
    )
    periods, _ = extract_fundamental_periods(
        filter_fundamental_facts(brk_cf), "BRK.B", date(2025, 1, 1), date(2026, 12, 31)
    )
    ann = next(p for p in periods if p.period_type is FundamentalPeriodType.ANNUAL)
    assert ann.instrument_id == "BRK-B"
    assert ann.revenue == pytest.approx(371_433e6)
    assert ann.net_profit == pytest.approx(88_995e6)
    assert ann.diluted_eps is None
    assert ann.diluted_shares is None
    assert ann.dividends_per_share is None
    assert SecFundamentalsStore(tmp_path).path_for("BRK.B") == SecFundamentalsStore(
        tmp_path
    ).path_for("BRK-B")


@dataclass
class _IntegratedEdgar:
    fetches: int = 0

    def filers(self, symbol: str) -> tuple[FilerWindow, ...]:
        return (FilerWindow(1, (), None, None),)

    def resolve_cik(self, symbol: str) -> int:
        return 1

    def ticker_cik_map(self) -> dict[str, int]:
        return {"XYZ": 1}

    def fetch_companyfacts(self, _cik: int) -> SecCompanyFacts:
        self.fetches += 1
        return _cf(
            {
                "Revenues": (
                    "USD",
                    [_flow("2024-01-01", "2024-12-31", 500e6, "2025-02-10", accn="a24")],
                ),
                "OperatingIncomeLoss": (
                    "USD",
                    [_flow("2024-01-01", "2024-12-31", 150e6, "2025-02-10", accn="a24")],
                ),
                "NetIncomeLoss": (
                    "USD",
                    [_flow("2024-01-01", "2024-12-31", 100e6, "2025-02-10", accn="a24")],
                ),
                "EarningsPerShareDiluted": (
                    "USD/shares",
                    [_flow("2024-01-01", "2024-12-31", 10.0, "2025-02-10", accn="a24")],
                ),
                "WeightedAverageNumberOfDilutedSharesOutstanding": (
                    "shares",
                    [_flow("2024-01-01", "2024-12-31", 10e6, "2025-02-10", accn="a24")],
                ),
                "WeightedAverageNumberOfSharesOutstandingBasic": (
                    "shares",
                    [_flow("2024-01-01", "2024-12-31", 10e6, "2025-02-10", accn="a24")],
                ),
                "NetCashProvidedByUsedInOperatingActivities": (
                    "USD",
                    [_flow("2024-01-01", "2024-12-31", 120e6, "2025-02-10", accn="a24")],
                ),
                "PaymentsToAcquirePropertyPlantAndEquipment": (
                    "USD",
                    [_flow("2024-01-01", "2024-12-31", 20e6, "2025-02-10", accn="a24")],
                ),
                "Assets": ("USD", [_inst("2024-12-31", 900e6, "2025-02-10", accn="a24")]),
                "Liabilities": ("USD", [_inst("2024-12-31", 500e6, "2025-02-10", accn="a24")]),
                "StockholdersEquity": (
                    "USD",
                    [_inst("2024-12-31", 400e6, "2025-02-10", accn="a24")],
                ),
            }
        )

    def fetch_submissions(self, _cik: int) -> dict[str, object]:
        return {
            "sic": "3571",
            "sicDescription": "Electronic Computers",
            "filings": {
                "recent": {
                    "form": ["10-K"],
                    "filingDate": ["2025-02-10"],
                    "acceptanceDateTime": ["2025-02-10T20:00:00.000Z"],
                    "items": [""],
                    "accessionNumber": ["a24"],
                    "primaryDocument": ["x.htm"],
                },
                "files": [],
            },
        }

    def fetch_submissions_page(self, name: str) -> dict[str, object]:
        raise AssertionError(name)


def test_build_company_fundamentals_writes_parquet_with_sic_metadata(tmp_path: Path) -> None:
    """build_company_fundamentals persists sec_fundamentals/<SYM>.parquet with SIC metadata."""
    edgar = _IntegratedEdgar()
    direct_store = SecFundamentalsStore(sec_fundamentals_dir(tmp_path / "fields"))
    direct = build_company_fundamentals(
        cast(SecXbrlClient, edgar), direct_store, ["XYZ"], end=date(2026, 12, 31)
    )
    assert [b.status for b in direct] == [FundamentalBuildStatus.BUILT]
    assert edgar.fetches == 1
    assert direct_store.exists("XYZ")
    snap = direct_store.latest_snapshot("XYZ")
    assert snap is not None
    assert snap.fiscal_period_end == date(2024, 12, 31)
    assert snap.company_metadata is not None
    assert snap.company_metadata.sic == "3571"
    assert snap.company_metadata.sic_description == "Electronic Computers"
    assert snap.period.revenue == pytest.approx(500e6)
    assert snap.period.operating_profit == pytest.approx(150e6)
    assert snap.period.capital_spending == pytest.approx(20e6)
    assert snap.period.total_liabilities == pytest.approx(500e6)
    assert len(FUNDAMENTAL_FIELD_NAMES) == 17
    assert SecFormType.ANNUAL_REPORT.value == "10-K"


def test_multiclass_eps_split_detection_and_dividend_rate_traps(tmp_path: Path) -> None:
    """GOOGL-style EPS-only 20x split detection, Visa-style quarterly-rate dividend refusal,
    and 4-quarter sum dividend TTM for quarterly-only dividend filers (AMT/BAC).
    """
    # 1) Multi-class GOOGL-style filer: no diluted_shares tag, but comparative EPS drops 20x
    #    while NetIncomeLoss for the exact same span stays unchanged.
    googl_acc = {
        "k21": _utc("2022-02-02T21:00:00"),
        "k22": _utc("2023-02-03T21:00:00"),
    }
    googl_cf = _cf(
        {
            "Revenues": (
                "USD",
                [
                    _flow("2021-01-01", "2021-12-31", 257_637e6, "2022-02-02", accn="k21"),
                    _flow("2022-01-01", "2022-12-31", 282_836e6, "2023-02-03", accn="k22"),
                ],
            ),
            "NetIncomeLoss": (
                "USD",
                [
                    _flow("2021-01-01", "2021-12-31", 76_033e6, "2022-02-02", accn="k21"),
                    _flow("2021-01-01", "2021-12-31", 76_033e6, "2023-02-03", accn="k22"),
                    _flow("2022-01-01", "2022-12-31", 59_972e6, "2023-02-03", accn="k22"),
                ],
            ),
            "EarningsPerShareDiluted": (
                "USD/shares",
                [
                    _flow("2021-01-01", "2021-12-31", 112.20, "2022-02-02", accn="k21"),
                    _flow("2021-01-01", "2021-12-31", 5.61, "2023-02-03", accn="k22"),
                    _flow("2022-01-01", "2022-12-31", 4.56, "2023-02-03", accn="k22"),
                ],
            ),
        }
    )
    g_periods, g_splits = extract_fundamental_periods(
        filter_fundamental_facts(googl_cf), "GOOGL", date(2021, 1, 1), date(2024, 1, 1), googl_acc
    )
    assert [(s.split_filing_date, s.ratio) for s in g_splits] == [(date(2023, 2, 3), 20.0)]
    store = SecFundamentalsStore(tmp_path / "sec_fundamentals")
    store.write("GOOGL", g_periods, g_splits)
    g_ann = store.read_periods("GOOGL", period_type=FundamentalPeriodType.ANNUAL)
    assert [p.diluted_eps for p in g_ann] == pytest.approx([5.61, 4.56])

    # Earnings restatement (NetIncomeLoss changed 2x alongside EPS) must NOT trigger a split.
    restatement_cf = _cf(
        {
            "NetIncomeLoss": (
                "USD",
                [
                    _flow("2021-01-01", "2021-12-31", 1_000e6, "2022-02-02", accn="r1"),
                    _flow("2021-01-01", "2021-12-31", 500e6, "2023-02-03", accn="r2"),
                ],
            ),
            "EarningsPerShareDiluted": (
                "USD/shares",
                [
                    _flow("2021-01-01", "2021-12-31", 10.0, "2022-02-02", accn="r1"),
                    _flow("2021-01-01", "2021-12-31", 5.0, "2023-02-03", accn="r2"),
                ],
            ),
        }
    )
    assert detect_split_events(filter_fundamental_facts(restatement_cf)) == ()

    # 2) Visa-style corrupted annual/YTD dividend tag (tags quarterly $0.67 on 6M/9M/12M spans).
    visa_cf = _cf(
        {
            "Revenues": (
                "USD",
                [
                    _qflow("2025-10-01", "2025-12-31", 10_000e6, "2026-01-30", accn="q1"),
                    _qflow("2026-01-01", "2026-03-31", 10_500e6, "2026-04-29", accn="q2"),
                    _qflow("2026-04-01", "2026-06-30", 11_000e6, "2026-07-29", accn="q3"),
                    _flow("2025-10-01", "2026-09-30", 45_000e6, "2026-11-05", accn="fy"),
                ],
            ),
            "CommonStockDividendsPerShareDeclared": (
                "USD/shares",
                [
                    _qflow("2025-10-01", "2025-12-31", 0.67, "2026-01-30", accn="q1"),
                    _qflow("2026-01-01", "2026-03-31", 0.67, "2026-04-29", accn="q2"),
                    _qflow("2025-10-01", "2026-03-31", 0.67, "2026-04-29", accn="q2"),
                    _qflow("2026-04-01", "2026-06-30", 0.67, "2026-07-29", accn="q3"),
                    _flow("2025-10-01", "2026-09-30", 0.67, "2026-11-05", accn="fy"),
                ],
            ),
        }
    )
    v_periods, _ = extract_fundamental_periods(
        filter_fundamental_facts(visa_cf), "V", date(2025, 1, 1), date(2027, 1, 1)
    )
    v_annual = next(p for p in v_periods if p.period_type is FundamentalPeriodType.ANNUAL)
    assert v_annual.dividends_per_share is None
    v_q1 = next(
        p
        for p in v_periods
        if p.period_type is FundamentalPeriodType.QUARTERLY
        and p.fiscal_period_end == date(2025, 12, 31)
    )
    assert v_q1.dividends_per_share == pytest.approx(0.67)

    # 3) AMT-style 4-quarter sum dividend TTM when 10-Qs only report standalone 3M dividends.
    amt_cf = _cf(
        {
            "Revenues": (
                "USD",
                [
                    _flow("2025-01-01", "2025-12-31", 10_644e6, "2026-02-24", accn="k25"),
                    _qflow("2026-01-01", "2026-03-31", 2_700e6, "2026-04-28", accn="q1"),
                    _qflow("2026-04-01", "2026-06-30", 2_750e6, "2026-07-28", accn="q2"),
                    _qflow("2026-07-01", "2026-09-30", 2_800e6, "2026-10-27", accn="q3"),
                ],
            ),
            "CommonStockDividendsPerShareDeclared": (
                "USD/shares",
                [_flow("2025-10-01", "2025-12-31", 1.70, "2026-02-24", accn="k25")],
            ),
            "CommonStockDividendsPerShareCashPaid": (
                "USD/shares",
                [
                    _qflow("2026-01-01", "2026-03-31", 1.70, "2026-04-28", accn="q1"),
                    _qflow("2026-04-01", "2026-06-30", 1.79, "2026-07-28", accn="q2"),
                    _qflow("2026-07-01", "2026-09-30", 1.79, "2026-10-27", accn="q3"),
                ],
            ),
        }
    )
    amt_periods, _ = extract_fundamental_periods(
        filter_fundamental_facts(amt_cf), "AMT", date(2025, 1, 1), date(2027, 1, 1)
    )
    amt_ttm_q3 = next(
        p
        for p in amt_periods
        if p.period_type is FundamentalPeriodType.TTM and p.fiscal_period_end == date(2026, 9, 30)
    )
    assert amt_ttm_q3.dividends_per_share == pytest.approx(1.70 + 1.70 + 1.79 + 1.79)


def test_cash_dividend_fallback_and_confirmed_zero_non_payers() -> None:
    """Common-stock cash dividend fallback covers DIS, V, dual-class payers, and true non-payers."""
    # DIS-style: instant-dated DPS (ignored/no double-count) + PaymentsOfDividendsCommonStock.
    dis_cf = _cf(
        {
            "Revenues": (
                "USD",
                [
                    _flow("2024-09-29", "2025-09-27", 94_000e6, "2025-11-13", accn="k25"),
                    _qflow("2025-09-28", "2026-03-28", 48_000e6, "2026-05-06", accn="q2"),
                    _flow("2025-09-28", "2026-10-03", 98_000e6, "2026-11-17", accn="k26"),
                ],
            ),
            "WeightedAverageNumberOfDilutedSharesOutstanding": (
                "shares",
                [
                    _flow("2024-09-29", "2025-09-27", 1_811e6, "2025-11-13", accn="k25"),
                    _flow("2025-09-28", "2026-10-03", 1_759e6, "2026-11-17", accn="k26"),
                ],
            ),
            "CommonStockDividendsPerShareCashPaid": (
                "USD/shares",
                [
                    _inst("2024-01-10", 0.30, "2024-02-07", accn="q1_24"),
                    _inst("2024-01-31", 0.30, "2024-02-07", accn="q1_24"),
                    _inst("2026-01-15", 0.75, "2026-11-17", accn="k26"),
                    _inst("2026-07-22", 0.75, "2026-11-17", accn="k26"),
                ],
            ),
            "PaymentsOfDividendsCommonStock": (
                "USD",
                [
                    _flow("2024-09-29", "2025-09-27", 1_803e6, "2025-11-13", accn="k25"),
                    _flow("2025-09-28", "2026-10-03", 2_634e6, "2026-11-17", accn="k26"),
                ],
            ),
        }
    )
    dis_periods, _ = extract_fundamental_periods(
        filter_fundamental_facts(dis_cf), "DIS", date(2024, 1, 1), date(2027, 1, 1)
    )
    dis_fy26 = next(
        p
        for p in dis_periods
        if p.period_type is FundamentalPeriodType.ANNUAL
        and p.fiscal_period_end == date(2026, 10, 3)
    )
    assert dis_fy26.dividends_per_share == pytest.approx(2_634e6 / 1_759e6, rel=1e-4)

    # Rate-tagged FY DPS ($0.67) dropped; DividendsCommonStock / filing-supplied EPS implied shares.
    v_cf = _cf(
        {
            "Revenues": (
                "USD",
                [
                    _qflow("2025-10-01", "2025-12-31", 10_000e6, "2026-01-30", accn="q1"),
                    _qflow("2026-01-01", "2026-03-31", 10_500e6, "2026-04-29", accn="q2"),
                    _qflow("2026-04-01", "2026-06-30", 11_000e6, "2026-07-29", accn="q3"),
                    _flow("2025-10-01", "2026-09-30", 45_000e6, "2026-11-05", accn="fy"),
                ],
            ),
            "NetIncomeLoss": (
                "USD",
                [_flow("2025-10-01", "2026-09-30", 23_504e6, "2026-11-05", accn="fy")],
            ),
            "EarningsPerShareDiluted": (
                "USD/shares",
                [_flow("2025-10-01", "2026-09-30", 12.32, "2026-11-05", accn="fy")],
            ),
            "CommonStockDividendsPerShareDeclared": (
                "USD/shares",
                [
                    _qflow("2025-10-01", "2025-12-31", 0.67, "2026-01-30", accn="q1"),
                    _qflow("2026-01-01", "2026-03-31", 0.67, "2026-04-29", accn="q2"),
                    _qflow("2026-04-01", "2026-06-30", 0.67, "2026-07-29", accn="q3"),
                    _flow("2025-10-01", "2026-09-30", 0.67, "2026-11-05", accn="fy"),
                ],
            ),
            "DividendsCommonStock": (
                "USD",
                [_flow("2025-10-01", "2026-09-30", 5_100e6, "2026-11-05", accn="fy")],
            ),
        }
    )
    v_periods, _ = extract_fundamental_periods(
        filter_fundamental_facts(v_cf), "V", date(2025, 1, 1), date(2027, 1, 1)
    )
    v_fy26 = next(p for p in v_periods if p.period_type is FundamentalPeriodType.ANNUAL)
    assert v_fy26.dividends_per_share == pytest.approx(5_100e6 / (23_504e6 / 12.32), rel=1e-4)

    # FOX-style: DividendsCommonStock ($243M) preferred over PaymentsOfDividends ($287M).
    fox_cf = _cf(
        {
            "Revenues": (
                "USD",
                [_flow("2025-07-01", "2026-06-30", 15_000e6, "2026-08-06", accn="k26")],
            ),
            "WeightedAverageNumberOfDilutedSharesOutstanding": (
                "shares",
                [_flow("2025-07-01", "2026-06-30", 439e6, "2026-08-06", accn="k26")],
            ),
            "DividendsCommonStock": (
                "USD",
                [_flow("2025-07-01", "2026-06-30", 243e6, "2026-08-06", accn="k26")],
            ),
            "PaymentsOfDividends": (
                "USD",
                [_flow("2025-07-01", "2026-06-30", 287e6, "2026-08-06", accn="k26")],
            ),
        }
    )
    fox_periods, _ = extract_fundamental_periods(
        filter_fundamental_facts(fox_cf), "FOX", date(2025, 1, 1), date(2027, 1, 1)
    )
    fox_fy26 = next(p for p in fox_periods if p.period_type is FundamentalPeriodType.ANNUAL)
    assert fox_fy26.dividends_per_share == pytest.approx(243e6 / 439e6, rel=1e-4)

    # STZ-style: PaymentsOfDividendsCommonStock excludes PaymentsOfDividendsMinorityInterest.
    stz_cf = _cf(
        {
            "Revenues": (
                "USD",
                [_flow("2025-03-01", "2026-02-28", 10_000e6, "2026-04-22", accn="k26")],
            ),
            "WeightedAverageNumberOfDilutedSharesOutstanding": (
                "shares",
                [_flow("2025-03-01", "2026-02-28", 175.568e6, "2026-04-22", accn="k26")],
            ),
            "PaymentsOfDividendsCommonStock": (
                "USD",
                [_flow("2025-03-01", "2026-02-28", 715.7e6, "2026-04-22", accn="k26")],
            ),
            "PaymentsOfDividendsMinorityInterest": (
                "USD",
                [_flow("2025-03-01", "2026-02-28", 62.5e6, "2026-04-22", accn="k26")],
            ),
        }
    )
    stz_periods, _ = extract_fundamental_periods(
        filter_fundamental_facts(stz_cf), "STZ", date(2025, 1, 1), date(2027, 1, 1)
    )
    stz_fy26 = next(p for p in stz_periods if p.period_type is FundamentalPeriodType.ANNUAL)
    assert stz_fy26.dividends_per_share == pytest.approx(715.7e6 / 175.568e6, rel=1e-4)

    # Bank/REIT preferred-dividend guard: refuse total PaymentsOfDividends when preferred > 0.
    bank_cf = _cf(
        {
            "Revenues": (
                "USD",
                [_flow("2025-01-01", "2025-12-31", 50_000e6, "2026-02-15", accn="k25")],
            ),
            "NetCashProvidedByUsedInOperatingActivities": (
                "USD",
                [_flow("2025-01-01", "2025-12-31", 12_000e6, "2026-02-15", accn="k25")],
            ),
            "WeightedAverageNumberOfDilutedSharesOutstanding": (
                "shares",
                [_flow("2025-01-01", "2025-12-31", 2_000e6, "2026-02-15", accn="k25")],
            ),
            "PaymentsOfDividends": (
                "USD",
                [_flow("2025-01-01", "2025-12-31", 500e6, "2026-02-15", accn="k25")],
            ),
            "DividendsPreferredStock": (
                "USD",
                [_flow("2025-01-01", "2025-12-31", 200e6, "2026-02-15", accn="k25")],
            ),
        }
    )
    bank_periods, _ = extract_fundamental_periods(
        filter_fundamental_facts(bank_cf), "BNK", date(2025, 1, 1), date(2027, 1, 1)
    )
    bank_fy25 = next(p for p in bank_periods if p.period_type is FundamentalPeriodType.ANNUAL)
    assert bank_fy25.dividends_per_share is None

    # Positive cash dividend without shares stays None (never 0.0).
    no_shares_cf = _cf(
        {
            "Revenues": (
                "USD",
                [_flow("2025-01-01", "2025-12-31", 10_000e6, "2026-02-17", accn="k25")],
            ),
            "NetCashProvidedByUsedInOperatingActivities": (
                "USD",
                [_flow("2025-01-01", "2025-12-31", 2_277e6, "2026-02-17", accn="k25")],
            ),
            "PaymentsOfDividendsCommonStock": (
                "USD",
                [_flow("2025-01-01", "2025-12-31", 1_085e6, "2026-02-17", accn="k25")],
            ),
        }
    )
    ns_periods, _ = extract_fundamental_periods(
        filter_fundamental_facts(no_shares_cf), "HSY", date(2025, 1, 1), date(2027, 1, 1)
    )
    ns_fy25 = next(p for p in ns_periods if p.period_type is FundamentalPeriodType.ANNUAL)
    assert ns_fy25.dividends_per_share is None

    # Negative sign convention fails closed to None (never negative or 0.0).
    neg_cf = _cf(
        {
            "Revenues": (
                "USD",
                [_flow("2025-01-01", "2025-12-31", 10_000e6, "2026-02-17", accn="k25")],
            ),
            "NetCashProvidedByUsedInOperatingActivities": (
                "USD",
                [_flow("2025-01-01", "2025-12-31", 2_000e6, "2026-02-17", accn="k25")],
            ),
            "WeightedAverageNumberOfDilutedSharesOutstanding": (
                "shares",
                [_flow("2025-01-01", "2025-12-31", 200e6, "2026-02-17", accn="k25")],
            ),
            "DividendsCommonStockCash": (
                "USD",
                [_flow("2025-01-01", "2025-12-31", -213e6, "2026-02-17", accn="k25")],
            ),
        }
    )
    neg_periods, _ = extract_fundamental_periods(
        filter_fundamental_facts(neg_cf), "NEG", date(2025, 1, 1), date(2027, 1, 1)
    )
    neg_fy25 = next(p for p in neg_periods if p.period_type is FundamentalPeriodType.ANNUAL)
    assert neg_fy25.dividends_per_share is None

    # Confirmed true non-payer (OCF present, no positive dividend tag) emits 0.0 on ANNUAL and TTM.
    non_payer_cf = _cf(
        {
            "Revenues": (
                "USD",
                [_flow("2025-01-01", "2025-12-31", 600_000e6, "2026-02-06", accn="k25")],
            ),
            "NetCashProvidedByUsedInOperatingActivities": (
                "USD",
                [_flow("2025-01-01", "2025-12-31", 139_000e6, "2026-02-06", accn="k25")],
            ),
            "WeightedAverageNumberOfDilutedSharesOutstanding": (
                "shares",
                [_flow("2025-01-01", "2025-12-31", 10_827e6, "2026-02-06", accn="k25")],
            ),
        }
    )
    np_periods, _ = extract_fundamental_periods(
        filter_fundamental_facts(non_payer_cf), "AMZN", date(2025, 1, 1), date(2027, 1, 1)
    )
    np_fy25 = next(p for p in np_periods if p.period_type is FundamentalPeriodType.ANNUAL)
    np_ttm = next(p for p in np_periods if p.period_type is FundamentalPeriodType.TTM)
    assert np_fy25.dividends_per_share == 0.0
    assert np_ttm.dividends_per_share == 0.0


def test_dividend_edge_cases_block_false_zeros_and_loss_year_share_spike() -> None:
    """Block false 0.0s (instant-only, zero-tag shadow, negative, dropped rate) and bad shares."""
    # Instant-only DPS + OCF (no USD flow) must stay None (never 0.0).
    inst_only_cf = _cf(
        {
            "Revenues": (
                "USD",
                [_flow("2025-01-01", "2025-12-31", 10_000e6, "2026-02-15", accn="k25")],
            ),
            "NetCashProvidedByUsedInOperatingActivities": (
                "USD",
                [_flow("2025-01-01", "2025-12-31", 2_000e6, "2026-02-15", accn="k25")],
            ),
            "CommonStockDividendsPerShareCashPaid": (
                "USD/shares",
                [_inst("2025-07-15", 0.75, "2026-02-15", accn="k25")],
            ),
        }
    )
    inst_ann = next(
        p
        for p in extract_fundamental_periods(
            filter_fundamental_facts(inst_only_cf), "INST", date(2025, 1, 1), date(2027, 1, 1)
        )[0]
        if p.period_type is FundamentalPeriodType.ANNUAL
    )
    assert inst_ann.dividends_per_share is None

    # 0.0 common tag must not shadow a positive sibling common tag or positive total tag.
    shadow_cf = _cf(
        {
            "Revenues": (
                "USD",
                [_flow("2025-01-01", "2025-12-31", 10_000e6, "2026-02-15", accn="k25")],
            ),
            "WeightedAverageNumberOfDilutedSharesOutstanding": (
                "shares",
                [_flow("2025-01-01", "2025-12-31", 1_000e6, "2026-02-15", accn="k25")],
            ),
            "PaymentsOfDividendsCommonStock": (
                "USD",
                [_flow("2025-01-01", "2025-12-31", 0.0, "2026-02-15", accn="k25")],
            ),
            "DividendsCommonStockCash": (
                "USD",
                [_flow("2025-01-01", "2025-12-31", 500e6, "2026-02-15", accn="k25")],
            ),
        }
    )
    shadow_ann = next(
        p
        for p in extract_fundamental_periods(
            filter_fundamental_facts(shadow_cf), "SHD", date(2025, 1, 1), date(2027, 1, 1)
        )[0]
        if p.period_type is FundamentalPeriodType.ANNUAL
    )
    assert shadow_ann.dividends_per_share == pytest.approx(0.5)

    # 0.0 common tag must not mask positive quarterly DPS tags.
    zero_vs_q_cf = _cf(
        {
            "Revenues": (
                "USD",
                [_flow("2025-01-01", "2025-12-31", 10_000e6, "2026-02-15", accn="k25")],
            ),
            "NetCashProvidedByUsedInOperatingActivities": (
                "USD",
                [_flow("2025-01-01", "2025-12-31", 2_000e6, "2026-02-15", accn="k25")],
            ),
            "PaymentsOfDividendsCommonStock": (
                "USD",
                [_flow("2025-01-01", "2025-12-31", 0.0, "2026-02-15", accn="k25")],
            ),
            "CommonStockDividendsPerShareDeclared": (
                "USD/shares",
                [_qflow("2025-01-01", "2025-03-31", 0.50, "2025-05-01", accn="q1")],
            ),
        }
    )
    zero_vs_q_ann = next(
        p
        for p in extract_fundamental_periods(
            filter_fundamental_facts(zero_vs_q_cf), "ZVQ", date(2025, 1, 1), date(2027, 1, 1)
        )[0]
        if p.period_type is FundamentalPeriodType.ANNUAL
    )
    assert zero_vs_q_ann.dividends_per_share is None

    # Negative interim cash dividend (FY omitted) + OCF must stay None (never 0.0).
    neg_q_cf = _cf(
        {
            "Revenues": (
                "USD",
                [_flow("2025-01-01", "2025-12-31", 10_000e6, "2026-02-15", accn="k25")],
            ),
            "NetCashProvidedByUsedInOperatingActivities": (
                "USD",
                [_flow("2025-01-01", "2025-12-31", 2_000e6, "2026-02-15", accn="k25")],
            ),
            "DividendsCommonStockCash": (
                "USD",
                [_qflow("2025-01-01", "2025-03-31", -100e6, "2025-05-01", accn="q1")],
            ),
        }
    )
    neg_q_ann = next(
        p
        for p in extract_fundamental_periods(
            filter_fundamental_facts(neg_q_cf), "NGQ", date(2025, 1, 1), date(2027, 1, 1)
        )[0]
        if p.period_type is FundamentalPeriodType.ANNUAL
    )
    assert neg_q_ann.dividends_per_share is None

    # Negative preferred dividend still blocks total PaymentsOfDividends fallback.
    neg_pref_cf = _cf(
        {
            "Revenues": (
                "USD",
                [_flow("2025-01-01", "2025-12-31", 50_000e6, "2026-02-15", accn="k25")],
            ),
            "WeightedAverageNumberOfDilutedSharesOutstanding": (
                "shares",
                [_flow("2025-01-01", "2025-12-31", 1_000e6, "2026-02-15", accn="k25")],
            ),
            "PaymentsOfDividends": (
                "USD",
                [_flow("2025-01-01", "2025-12-31", 500e6, "2026-02-15", accn="k25")],
            ),
            "DividendsPreferredStock": (
                "USD",
                [_flow("2025-01-01", "2025-12-31", -200e6, "2026-02-15", accn="k25")],
            ),
        }
    )
    neg_pref_ann = next(
        p
        for p in extract_fundamental_periods(
            filter_fundamental_facts(neg_pref_cf), "NPR", date(2025, 1, 1), date(2027, 1, 1)
        )[0]
        if p.period_type is FundamentalPeriodType.ANNUAL
    )
    assert neg_pref_ann.dividends_per_share is None

    # Rate-tagger FY dropped with 0 quarters in FY2025 must stay None (never 0.0).
    rate_cf = _cf(
        {
            "Revenues": (
                "USD",
                [
                    _flow("2024-01-01", "2024-12-31", 10_000e6, "2025-02-15", accn="k24"),
                    _flow("2025-01-01", "2025-12-31", 11_000e6, "2026-02-15", accn="k25"),
                ],
            ),
            "NetCashProvidedByUsedInOperatingActivities": (
                "USD",
                [_flow("2025-01-01", "2025-12-31", 2_500e6, "2026-02-15", accn="k25")],
            ),
            "CommonStockDividendsPerShareDeclared": (
                "USD/shares",
                [
                    _qflow("2024-01-01", "2024-03-31", 0.50, "2024-05-01", accn="q1_24"),
                    _qflow("2024-04-01", "2024-06-30", 0.50, "2024-08-01", accn="q2_24"),
                    _flow("2024-01-01", "2024-12-31", 0.50, "2025-02-15", accn="k24"),
                    _flow("2025-01-01", "2025-12-31", 0.60, "2026-02-15", accn="k25"),
                ],
            ),
        }
    )
    rate_fy25 = next(
        p
        for p in extract_fundamental_periods(
            filter_fundamental_facts(rate_cf), "RTE", date(2024, 1, 1), date(2027, 1, 1)
        )[0]
        if p.period_type is FundamentalPeriodType.ANNUAL
        and p.fiscal_period_end == date(2025, 12, 31)
    )
    assert rate_fy25.dividends_per_share is None

    # Loss-year dual-class share mismatch (TSN FY2023 shape) fails closed to None.
    tsn_loss_cf = _cf(
        {
            "Revenues": (
                "USD",
                [_flow("2022-10-02", "2023-09-30", 52_881e6, "2023-11-13", accn="k23")],
            ),
            "NetIncomeLoss": (
                "USD",
                [_flow("2022-10-02", "2023-09-30", -648e6, "2023-11-13", accn="k23")],
            ),
            "EarningsPerShareDiluted": (
                "USD/shares",
                [_flow("2022-10-02", "2023-09-30", -1.87, "2023-11-13", accn="k23")],
            ),
            "WeightedAverageNumberOfDilutedSharesOutstanding": (
                "shares",
                [_flow("2022-10-02", "2023-09-30", 284e6, "2023-11-13", accn="k23")],
            ),
            "PaymentsOfDividendsCommonStock": (
                "USD",
                [_flow("2022-10-02", "2023-09-30", 670e6, "2023-11-13", accn="k23")],
            ),
        }
    )
    tsn_loss_ann = next(
        p
        for p in extract_fundamental_periods(
            filter_fundamental_facts(tsn_loss_cf), "TSN", date(2022, 1, 1), date(2025, 1, 1)
        )[0]
        if p.period_type is FundamentalPeriodType.ANNUAL
    )
    assert tsn_loss_ann.dividends_per_share is None


def _ttm_at(companyfacts: SecCompanyFacts, end: date) -> list[SecFundamentalPeriod]:
    periods, _ = extract_fundamental_periods(
        filter_fundamental_facts(companyfacts), "XYZ", date(2018, 1, 1), date(2027, 1, 1)
    )
    return [
        p
        for p in periods
        if p.period_type is FundamentalPeriodType.TTM and p.fiscal_period_end == end
    ]


def test_a_partial_revenue_tag_never_fills_a_refused_trailing_year() -> None:
    """AMT: the restated prior year refuses total revenue; contract revenue is only a part."""
    lease, contract = "Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax"
    spans = {
        lease: (11_144e6, 8_357e6, 7_556e6, 7_580e6),
        contract: (787e6, 590e6, 583e6, 560e6),
    }
    companyfacts = _cf(
        {
            tag: (
                "USD",
                [
                    _qflow("2023-01-01", "2023-09-30", first, "2023-10-26", accn="q23"),
                    _flow("2023-01-01", "2023-12-31", year, "2024-02-27", accn="k23"),
                    _qflow("2023-01-01", "2023-09-30", restated, "2024-10-29", accn="q24"),
                    _qflow("2024-01-01", "2024-09-30", current, "2024-10-29", accn="q24"),
                ],
            )
            for tag, (year, first, restated, current) in spans.items()
        }
    )
    assert [p.revenue for p in _ttm_at(companyfacts, date(2024, 9, 30))] in ([], [None])


@pytest.mark.parametrize(
    ("investment_ends", "fiscal_year_cash"),
    (
        ((), 10_605e6),  # never states investments: cash is the figure
        (("2025-10-26",), None),  # states them, but not in this filing's standard tags (NVDA)
        (("2025-10-26", "2025-01-26"), 10_605e6),  # tags them in this filing: now zero
    ),
)
def test_cash_alone_is_not_reported_for_a_filer_whose_investments_are_unreadable(
    investment_ends: tuple[str, ...], fiscal_year_cash: float | None
) -> None:
    held = [
        _inst(end, 39e9, "2025-11-19", form="10-Q", accn="q3")
        if end == "2025-10-26"
        else _inst(end, 34e9, "2026-02-25", accn="k")
        for end in investment_ends
    ]
    companyfacts = _cf(
        {
            "Revenues": ("USD", [_flow("2025-01-27", "2026-01-25", 2e11, "2026-02-25", accn="k")]),
            "CashAndCashEquivalentsAtCarryingValue": (
                "USD",
                [_inst("2026-01-25", 10_605e6, "2026-02-25", accn="k")],
            ),
            "DebtSecuritiesCurrent": ("USD", held),
        }
    )
    (period,) = _ttm_at(companyfacts, date(2026, 1, 25))
    assert period.cash_and_short_term_investments == fiscal_year_cash


@pytest.mark.parametrize(("quarter", "annual_kept"), ((0.25, False), (0.0625, True)))
def test_a_filer_proven_to_tag_a_rate_keeps_only_dividends_its_quarters_add_up_to(
    quarter: float, annual_kept: bool
) -> None:
    """Visa: FY2019 files $0.25 for the year; its four $0.25 quarters are filed a year later.
    FY2018 has no quarters, so once the filer is proven its annual figure is unconfirmable."""
    quarters = [
        ("2018-10-01", "2018-12-31"),
        ("2019-01-01", "2019-03-31"),
        ("2019-04-01", "2019-06-30"),
        ("2019-07-01", "2019-09-30"),
    ]
    companyfacts = _cf(
        {
            "Revenues": (
                "USD",
                [
                    _flow("2017-10-01", "2018-09-30", 20e9, "2018-11-16", accn="k18"),
                    _flow("2018-10-01", "2019-09-30", 23e9, "2019-11-14", accn="k19"),
                ],
            ),
            "CommonStockDividendsPerShareDeclared": (
                "USD/shares",
                [
                    _flow("2017-10-01", "2018-09-30", 0.21, "2018-11-16", accn="k18"),
                    _flow("2018-10-01", "2019-09-30", 0.25, "2019-11-14", accn="k19"),
                    *(_flow(a, b, quarter, "2020-11-19", accn="k20") for a, b in quarters),
                ],
            ),
        }
    )
    periods, _ = extract_fundamental_periods(
        filter_fundamental_facts(companyfacts), "V", date(2018, 1, 1), date(2019, 12, 31)
    )
    annual = [
        p.dividends_per_share for p in periods if p.period_type is FundamentalPeriodType.ANNUAL
    ]
    assert annual == ([0.21, 0.25] if annual_kept else [None, None])


def test_live_20_company_edge_cases_opening_equity_53w_q4_dividends_and_liquidated_investments(
    tmp_path: Path,
) -> None:
    """Opening-equity instants never emit periods; 17-week 53w Q4 derives flows; a single-quarter
    cumulative dividend typo never drops valid 6M/9M spans; 10-K quarterly table feeds 4Q TTM;
    liquidated ($0) prior investments allow cash-only; and a 10-Q comparative backfills annual BS.
    """
    # 1) Opening-balance-sheet equity instant (BA 2020-01-01 CECL / BRK.B 2021-01-01 LDTI)
    #    must not create a ghost quarterly or TTM period.
    opening_cf = _cf(
        {
            "Revenues": (
                "USD",
                [_qflow("2020-01-01", "2020-03-31", 16_908e6, "2020-04-29", accn="q1")],
            ),
            "StockholdersEquity": (
                "USD",
                [
                    _inst("2020-01-01", -8_462e6, "2020-04-29", form="10-Q", accn="q1"),
                    _inst("2020-03-31", -9_127e6, "2020-04-29", form="10-Q", accn="q1"),
                ],
            ),
        }
    )
    op_periods, _ = extract_fundamental_periods(
        filter_fundamental_facts(opening_cf), "BA", date(2019, 1, 1), date(2021, 1, 1)
    )
    assert {p.fiscal_period_end for p in op_periods} == {date(2020, 3, 31)}

    # 2) Costco-style 53-week fiscal year: 36-week Q3 YTD (252d) + 17-week Q4 (119d).
    cost_cf = _cf(
        {
            "Revenues": (
                "USD",
                [
                    _qflow("2022-08-29", "2023-05-07", 163_340e6, "2023-06-06", accn="q3"),
                    _flow("2022-08-29", "2023-09-03", 242_290e6, "2023-10-11", accn="fy"),
                ],
            ),
        }
    )
    cost_periods, _ = extract_fundamental_periods(
        filter_fundamental_facts(cost_cf), "COST", date(2022, 1, 1), date(2024, 1, 1)
    )
    cost_q4 = next(
        p
        for p in cost_periods
        if p.period_type is FundamentalPeriodType.QUARTERLY
        and p.fiscal_period_end == date(2023, 9, 3)
    )
    assert cost_q4.revenue == pytest.approx(242_290e6 - 163_340e6)

    # 3) JPM-style cumulative dividend mis-tagged on Q2 3M ($1.60 instead of $0.80) must NOT
    #    drop valid 6M ($1.60) or 9M ($2.50) totals, so Q4 ($0.90) derives cleanly.
    jpm_cf = _cf(
        {
            "Revenues": (
                "USD",
                [
                    _qflow("2019-01-01", "2019-03-31", 29_000e6, "2019-05-02", accn="q1"),
                    _qflow("2019-04-01", "2019-06-30", 29_500e6, "2019-08-06", accn="q2"),
                    _qflow("2019-07-01", "2019-09-30", 30_000e6, "2019-11-04", accn="q3"),
                    _flow("2019-01-01", "2019-12-31", 115_000e6, "2020-02-25", accn="fy"),
                    _qflow("2020-04-01", "2020-06-30", 33_000e6, "2020-08-03", accn="q2_20"),
                ],
            ),
            "CommonStockDividendsPerShareDeclared": (
                "USD/shares",
                [
                    _qflow("2019-01-01", "2019-03-31", 0.80, "2019-05-02", accn="q1"),
                    _qflow("2019-04-01", "2019-06-30", 1.60, "2019-08-06", accn="q2"),
                    _qflow("2019-07-01", "2019-09-30", 0.90, "2019-11-04", accn="q3"),
                    _qflow("2019-01-01", "2019-09-30", 2.50, "2019-11-04", accn="q3"),
                    _flow("2019-01-01", "2019-12-31", 3.40, "2020-02-25", accn="fy"),
                    _qflow("2019-04-01", "2019-06-30", 0.80, "2020-08-03", accn="q2_20"),
                    _qflow("2019-01-01", "2019-06-30", 1.60, "2020-08-03", accn="q2_20"),
                ],
            ),
        }
    )
    jpm_periods, _ = extract_fundamental_periods(
        filter_fundamental_facts(jpm_cf), "JPM", date(2019, 1, 1), date(2020, 12, 31)
    )
    jpm_q4 = next(
        p
        for p in jpm_periods
        if p.period_type is FundamentalPeriodType.QUARTERLY
        and p.fiscal_period_end == date(2019, 12, 31)
    )
    assert jpm_q4.dividends_per_share == pytest.approx(0.90)

    # 4) BAC-style 4-quarter dividend TTM when Q2 came from a 10-K quarterly table filed
    #    before the Q1 next-year 10-Q.
    bac_cf = _cf(
        {
            "Revenues": (
                "USD",
                [
                    _qflow("2024-07-01", "2024-09-30", 25_000e6, "2024-10-29", accn="q3_24"),
                    _flow("2024-01-01", "2024-12-31", 101_000e6, "2025-02-25", accn="k24"),
                    _qflow("2025-01-01", "2025-03-31", 27_000e6, "2025-04-30", accn="q1_25"),
                ],
            ),
            "CommonStockDividendsPerShareDeclared": (
                "USD/shares",
                [
                    _qflow("2024-07-01", "2024-09-30", 0.26, "2024-10-29", accn="q3_24"),
                    _flow("2024-04-01", "2024-06-30", 0.24, "2025-02-25", accn="k24"),
                    _flow("2024-10-01", "2024-12-31", 0.26, "2025-02-25", accn="k24"),
                    _qflow("2025-01-01", "2025-03-31", 0.26, "2025-04-30", accn="q1_25"),
                ],
            ),
        }
    )
    bac_periods, _ = extract_fundamental_periods(
        filter_fundamental_facts(bac_cf), "BAC", date(2024, 1, 1), date(2026, 1, 1)
    )
    bac_ttm = next(
        p
        for p in bac_periods
        if p.period_type is FundamentalPeriodType.TTM and p.fiscal_period_end == date(2025, 3, 31)
    )
    assert bac_ttm.dividends_per_share == pytest.approx(0.24 + 0.26 + 0.26 + 0.26)

    # 5) PG FY2020 shape: prior year-end had positive ST investments, but the most recent
    #    prior quarter explicitly reported $0.0 -> FY2020 cash-only ($16.181B) is accepted.
    pg_cf = _cf(
        {
            "Revenues": (
                "USD",
                [_flow("2019-07-01", "2020-06-30", 70_950e6, "2020-08-06", accn="k20")],
            ),
            "AvailableForSaleSecuritiesCurrent": (
                "USD",
                [
                    _inst("2019-06-30", 6_048e6, "2020-04-20", form="10-Q", accn="q3_20"),
                    _inst("2020-03-31", 0.0, "2020-04-20", form="10-Q", accn="q3_20"),
                ],
            ),
            "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents": (
                "USD",
                [_inst("2020-06-30", 16_181e6, "2020-08-06", accn="k20")],
            ),
        }
    )
    pg_periods, _ = extract_fundamental_periods(
        filter_fundamental_facts(pg_cf), "PG", date(2019, 1, 1), date(2021, 1, 1)
    )
    pg_ann = next(p for p in pg_periods if p.period_type is FundamentalPeriodType.ANNUAL)
    assert pg_ann.cash_and_short_term_investments == pytest.approx(16_181e6)

    # 6) NVDA FY26 shape: 10-K lacks standard ST-investment tag -> annual row is None on 10-K
    #    date and backfills PIT when Q1 10-Q reports the comparative year-end balance sheet.
    nvda_acc = {
        "q3_26": _utc("2025-11-19T21:00:00"),
        "k26": _utc("2026-02-25T21:00:00"),
        "q1_27": _utc("2026-05-20T21:00:00"),
    }
    nvda_cf = _cf(
        {
            "Revenues": (
                "USD",
                [_flow("2025-01-27", "2026-01-25", 215_938e6, "2026-02-25", accn="k26")],
            ),
            "CashAndCashEquivalentsAtCarryingValue": (
                "USD",
                [
                    _inst("2026-01-25", 10_605e6, "2026-02-25", accn="k26"),
                    _inst("2026-01-25", 10_605e6, "2026-05-20", form="10-Q", accn="q1_27"),
                ],
            ),
            "MarketableSecuritiesCurrent": (
                "USD",
                [_inst("2025-10-26", 49_122e6, "2025-11-19", form="10-Q", accn="q3_26")],
            ),
            "DebtSecuritiesCurrent": (
                "USD",
                [_inst("2026-01-25", 39_065e6, "2026-05-20", form="10-Q", accn="q1_27")],
            ),
        }
    )
    nvda_periods, nvda_splits = extract_fundamental_periods(
        filter_fundamental_facts(nvda_cf), "NVDA", date(2025, 1, 1), date(2027, 1, 1), nvda_acc
    )
    store = SecFundamentalsStore(tmp_path / "nvda_fy26_backfill")
    store.write("NVDA", nvda_periods, nvda_splits)
    pre = store.read_periods(
        "NVDA", period_type=FundamentalPeriodType.ANNUAL, as_of=_utc("2026-05-20T20:59:59")
    )
    assert pre[0].cash_and_short_term_investments is None
    post = store.read_periods(
        "NVDA", period_type=FundamentalPeriodType.ANNUAL, as_of=_utc("2026-05-20T21:00:00")
    )
    assert post[0].filing_date == date(2026, 5, 20)
    assert post[0].cash_and_short_term_investments == pytest.approx(10_605e6 + 39_065e6)


def test_build_company_fundamentals_isolates_vendor_errors_and_raises_programming_bugs(
    tmp_path: Path,
) -> None:
    """SOURCE_ISOLATED_ERRORS yield FAILED; TypeError and AttributeError propagate loudly."""

    @dataclass
    class _FailingClient:
        exc: Exception

        def filers(self, symbol: str) -> tuple[FilerWindow, ...]:
            return (FilerWindow(1, (), None, None),)

        def resolve_cik(self, symbol: str) -> int:
            return 1

        def ticker_cik_map(self) -> dict[str, int]:
            return {"XYZ": 1}

        def fetch_companyfacts(self, _cik: int) -> SecCompanyFacts:
            raise self.exc

    store = SecFundamentalsStore(tmp_path / "isolation")
    isolated = build_company_fundamentals(
        cast(SecXbrlClient, _FailingClient(RuntimeError("edgar 503"))), store, ["XYZ"]
    )
    assert [(r.status, r.error_type) for r in isolated] == [
        (FundamentalBuildStatus.FAILED, "RuntimeError")
    ]
    with pytest.raises(AttributeError, match="internal bug"):
        build_company_fundamentals(
            cast(SecXbrlClient, _FailingClient(AttributeError("internal bug"))), store, ["XYZ"]
        )
    with pytest.raises(TypeError, match="type bug"):
        build_company_fundamentals(
            cast(SecXbrlClient, _FailingClient(TypeError("type bug"))), store, ["XYZ"]
        )


def test_unverified_split_discontinuity_blocks_comparative_backfill_row(tmp_path: Path) -> None:
    """Comparative backfill on a pre-discontinuity period stays split_basis_verified=False."""
    acc = {
        "k21": _utc("2022-02-15T21:00:00"),
        "k22": _utc("2023-02-15T21:00:00"),
        "k23": _utc("2024-02-15T21:00:00"),
    }
    cf = _cf(
        {
            "Revenues": (
                "USD",
                [
                    _flow("2021-01-01", "2021-12-31", 10_000e6, "2022-02-15", accn="k21"),
                    _flow("2022-01-01", "2022-12-31", 12_000e6, "2023-02-15", accn="k22"),
                    _flow("2023-01-01", "2023-12-31", 13_000e6, "2024-02-15", accn="k23"),
                ],
            ),
            "NetIncomeLoss": (
                "USD",
                [
                    _flow("2021-01-01", "2021-12-31", 1_000e6, "2022-02-15", accn="k21"),
                    _flow("2022-01-01", "2022-12-31", 1_200e6, "2023-02-15", accn="k22"),
                    _flow("2023-01-01", "2023-12-31", 1_300e6, "2024-02-15", accn="k23"),
                ],
            ),
            "WeightedAverageNumberOfDilutedSharesOutstanding": (
                "shares",
                [
                    _flow("2021-01-01", "2021-12-31", 100e6, "2022-02-15", accn="k21"),
                    _flow("2022-01-01", "2022-12-31", 500e6, "2023-02-15", accn="k22"),
                    _flow("2023-01-01", "2023-12-31", 500e6, "2024-02-15", accn="k23"),
                ],
            ),
            "EarningsPerShareDiluted": (
                "USD/shares",
                [
                    _flow("2021-01-01", "2021-12-31", 10.0, "2022-02-15", accn="k21"),
                    _flow("2022-01-01", "2022-12-31", 2.4, "2023-02-15", accn="k22"),
                    _flow("2023-01-01", "2023-12-31", 2.6, "2024-02-15", accn="k23"),
                ],
            ),
            "PaymentsToAcquirePropertyPlantAndEquipment": (
                "USD",
                [
                    _flow("2021-01-01", "2021-12-31", 50e6, "2024-02-15", accn="k23"),
                    _flow("2022-01-01", "2022-12-31", 60e6, "2023-02-15", accn="k22"),
                    _flow("2023-01-01", "2023-12-31", 70e6, "2024-02-15", accn="k23"),
                ],
            ),
        }
    )
    periods, splits = extract_fundamental_periods(
        filter_fundamental_facts(cf), "JUMP", date(2021, 1, 1), date(2025, 1, 1), acc
    )
    store = SecFundamentalsStore(tmp_path / "jump_backfill")
    store.write("JUMP", periods, splits)
    annuals = store.read_periods("JUMP", period_type=FundamentalPeriodType.ANNUAL)
    fy21 = next(p for p in annuals if p.fiscal_period_end == date(2021, 12, 31))
    fy22 = next(p for p in annuals if p.fiscal_period_end == date(2022, 12, 31))
    assert fy21.capital_spending == pytest.approx(50e6)
    assert fy21.split_basis_verified is False
    assert fy21.diluted_eps is None
    assert fy21.diluted_shares is None
    assert fy22.split_basis_verified is True
    assert fy22.diluted_eps == pytest.approx(2.4)


def test_split_aware_per_share_ttm_normalizes_current_when_year_accepted_after_split() -> None:
    """Comparative FY 10-K accepted after a split and Q2 10-Q yields post-split TTM EPS."""
    acc = {
        "q3_23": _utc("2023-11-01T20:00:00"),
        "q2_24": _utc("2024-08-01T20:00:00"),
        "q3_24": _utc("2024-11-01T20:00:00"),
        "k24": _utc("2025-02-01T20:00:00"),
    }
    cf = _cf(
        {
            "Revenues": (
                "USD",
                [
                    _qflow("2023-01-01", "2023-09-30", 7_500e6, "2023-11-01", accn="q3_23"),
                    _qflow("2023-01-01", "2023-06-30", 5_000e6, "2024-08-01", accn="q2_24"),
                    _qflow("2024-01-01", "2024-06-30", 6_000e6, "2024-08-01", accn="q2_24"),
                    _qflow("2023-01-01", "2023-09-30", 7_500e6, "2024-11-01", accn="q3_24"),
                    _qflow("2024-01-01", "2024-09-30", 9_000e6, "2024-11-01", accn="q3_24"),
                    _flow("2023-01-01", "2023-12-31", 10_000e6, "2025-02-01", accn="k24"),
                    _flow("2024-01-01", "2024-12-31", 12_000e6, "2025-02-01", accn="k24"),
                ],
            ),
            "WeightedAverageNumberOfDilutedSharesOutstanding": (
                "shares",
                [
                    _qflow("2023-01-01", "2023-09-30", 100e6, "2023-11-01", accn="q3_23"),
                    _qflow("2023-01-01", "2023-06-30", 100e6, "2024-08-01", accn="q2_24"),
                    _qflow("2024-01-01", "2024-06-30", 100e6, "2024-08-01", accn="q2_24"),
                    _qflow("2023-01-01", "2023-09-30", 1_000e6, "2024-11-01", accn="q3_24"),
                    _qflow("2024-01-01", "2024-09-30", 1_000e6, "2024-11-01", accn="q3_24"),
                    _flow("2023-01-01", "2023-12-31", 1_000e6, "2025-02-01", accn="k24"),
                    _flow("2024-01-01", "2024-12-31", 1_000e6, "2025-02-01", accn="k24"),
                ],
            ),
            "EarningsPerShareDiluted": (
                "USD/shares",
                [
                    _qflow("2023-01-01", "2023-09-30", 7.5, "2023-11-01", accn="q3_23"),
                    _qflow("2023-01-01", "2023-06-30", 5.0, "2024-08-01", accn="q2_24"),
                    _qflow("2024-01-01", "2024-06-30", 6.0, "2024-08-01", accn="q2_24"),
                    _qflow("2023-01-01", "2023-09-30", 0.75, "2024-11-01", accn="q3_24"),
                    _flow("2023-01-01", "2023-12-31", 1.0, "2025-02-01", accn="k24"),
                    _flow("2024-01-01", "2024-12-31", 1.2, "2025-02-01", accn="k24"),
                ],
            ),
        }
    )
    periods, splits = extract_fundamental_periods(
        filter_fundamental_facts(cf), "SPLT", date(2023, 1, 1), date(2025, 12, 31), acc
    )
    assert len(splits) == 1 and splits[0].ratio == pytest.approx(10.0)
    ttm_q2_rows = [
        p
        for p in periods
        if p.period_type is FundamentalPeriodType.TTM and p.fiscal_period_end == date(2024, 6, 30)
    ]
    assert len(ttm_q2_rows) == 2
    assert ttm_q2_rows[0].accepted_at == acc["q2_24"]
    assert ttm_q2_rows[0].diluted_eps is None
    assert ttm_q2_rows[1].accepted_at == acc["k24"]
    assert ttm_q2_rows[1].diluted_eps == pytest.approx(1.1)


def test_non_finite_split_ratios_and_adjusted_store_writes_are_rejected(tmp_path: Path) -> None:
    """NaN/Inf split ratios/factors raise ValueError, and store.write refuses split_factor != 1."""
    ts = _utc("2024-05-01T20:00:00")
    for bad in (float("nan"), float("inf"), float("-inf"), 0.0, -2.0):
        with pytest.raises(ValueError, match="finite and strictly positive"):
            SecSplitEvent(split_accepted_at=ts, split_filing_date=date(2024, 5, 1), ratio=bad)
        with pytest.raises(ValueError, match="finite and strictly positive"):
            SecFundamentalPeriod(
                instrument_id="AAPL",
                period_type=FundamentalPeriodType.ANNUAL,
                form="10-K",
                fiscal_period_end=date(2024, 3, 31),
                filing_date=date(2024, 5, 1),
                accepted_at=ts,
                split_factor=bad,
            )

    adjusted = SecFundamentalPeriod(
        instrument_id="AAPL",
        period_type=FundamentalPeriodType.ANNUAL,
        form="10-K",
        fiscal_period_end=date(2024, 3, 31),
        filing_date=date(2024, 5, 1),
        accepted_at=ts,
        split_factor=4.0,
    )
    store = SecFundamentalsStore(tmp_path / "reject_adjusted")
    with pytest.raises(ValueError, match="as-filed periods only"):
        store.write("AAPL", [adjusted])


def _annual_facts(year: int, revenue: float, accn: str) -> SecCompanyFacts:
    filed = f"{year + 1}-02-15"
    return _cf(
        {
            "Revenues": (
                "USD",
                [_flow(f"{year}-01-01", f"{year}-12-31", revenue, filed, accn=accn)],
            ),
            "NetIncomeLoss": (
                "USD",
                [_flow(f"{year}-01-01", f"{year}-12-31", revenue * 0.05, filed, accn=accn)],
            ),
            "NetCashProvidedByUsedInOperatingActivities": (
                "USD",
                [_flow(f"{year}-01-01", f"{year}-12-31", revenue * 0.08, filed, accn=accn)],
            ),
            "PaymentsToAcquirePropertyPlantAndEquipment": (
                "USD",
                [_flow(f"{year}-01-01", f"{year}-12-31", revenue * 0.02, filed, accn=accn)],
            ),
            "Assets": ("USD", [_inst(f"{year}-12-31", revenue, filed, accn=accn)]),
            "Liabilities": ("USD", [_inst(f"{year}-12-31", revenue * 0.6, filed, accn=accn)]),
            "StockholdersEquity": (
                "USD",
                [_inst(f"{year}-12-31", revenue * 0.4, filed, accn=accn)],
            ),
        }
    )


def test_syy_fundamentals_merge_predecessor_registrant_history(tmp_path: Path) -> None:
    """SYY's seeded predecessor CIK 96021 supplies history the successor CIK does not hold."""
    ledger = SecSymbolLedger(LocalStorageBackend(tmp_path / "ledger"))
    ledger.observe({"SYY": 2134688}, date(2026, 12, 7))
    window = ledger.filers("SYY")
    assert window == (FilerWindow(2134688, (96021,), None, None),)
    assert window[0].ciks == (96021, 2134688)

    @dataclass
    class _SyyEdgar:
        fetched: tuple[int, ...] = ()

        def filers(self, symbol: str) -> tuple[FilerWindow, ...]:
            assert symbol == "SYY"
            return window

        def resolve_cik(self, symbol: str) -> int:
            return 2134688

        def ticker_cik_map(self) -> dict[str, int]:
            return {"SYY": 2134688}

        def fetch_companyfacts(self, cik: int) -> SecCompanyFacts:
            self.fetched = (*self.fetched, cik)
            if cik == 96021:
                return _annual_facts(2023, 70_000e6, "syy-pred-23")
            if cik == 2134688:
                return _annual_facts(2025, 80_000e6, "syy-succ-25")
            raise AssertionError(cik)

        def fetch_submissions(self, _cik: int) -> dict[str, object]:
            return {
                "sic": "5140",
                "sicDescription": "Wholesale-Groceries",
                "filings": {
                    "recent": {
                        "form": [],
                        "filingDate": [],
                        "acceptanceDateTime": [],
                        "items": [],
                        "accessionNumber": [],
                        "primaryDocument": [],
                    },
                    "files": [],
                },
            }

        def fetch_submissions_page(self, name: str) -> dict[str, object]:
            raise AssertionError(name)

    edgar = _SyyEdgar()
    store = SecFundamentalsStore(tmp_path / "syy")
    results = build_company_fundamentals(
        cast(SecXbrlClient, edgar), store, ["SYY"], end=date(2026, 12, 31)
    )
    assert [item.status for item in results] == [FundamentalBuildStatus.BUILT]
    assert edgar.fetched == (96021, 2134688)
    annuals = store.read_periods("SYY", period_type=FundamentalPeriodType.ANNUAL)
    ends = {period.fiscal_period_end: period.revenue for period in annuals}
    assert ends[date(2023, 12, 31)] == pytest.approx(70_000e6)
    assert ends[date(2025, 12, 31)] == pytest.approx(80_000e6)
    before_successor = store.read_periods(
        "SYY",
        period_type=FundamentalPeriodType.ANNUAL,
        as_of=_utc("2025-01-01T00:00:00"),
    )
    assert [period.fiscal_period_end for period in before_successor] == [date(2023, 12, 31)]
    assert before_successor[0].revenue == pytest.approx(70_000e6)


def test_lly_other_ppe_capex_tag_extracts_annual_quarterly_ttm_and_fcf() -> None:
    """LLY's PaymentsToAcquireOtherPropertyPlantAndEquipment populates CapEx and FCF."""
    assert (
        FUNDAMENTAL_FILING_TAG_SPEC.tag_unit_key["PaymentsToAcquireOtherPropertyPlantAndEquipment"]
        == "USD"
    )
    accn_q3_25 = "0000059478-25-000201"
    accn_fy_25 = "0000059478-26-000030"
    accn_q2_26 = "0000059478-26-000120"
    accn_q3_26 = "0000059478-26-000210"
    accepted = {
        accn_q3_25: _utc("2025-10-30T13:00:00"),
        accn_fy_25: _utc("2026-02-12T13:00:00"),
        accn_q2_26: _utc("2026-08-05T13:00:00"),
        accn_q3_26: _utc("2026-10-29T13:00:00"),
    }
    companyfacts = _cf(
        {
            "Revenues": (
                "USD",
                [
                    _qflow("2025-01-01", "2025-09-30", 45_000e6, "2025-10-30", accn=accn_q3_25),
                    _flow("2025-01-01", "2025-12-31", 65_000e6, "2026-02-12", accn=accn_fy_25),
                    _qflow("2026-01-01", "2026-06-30", 38_000e6, "2026-08-05", accn=accn_q2_26),
                    _qflow("2026-01-01", "2026-09-30", 60_000e6, "2026-10-29", accn=accn_q3_26),
                    _qflow("2025-01-01", "2025-09-30", 45_000e6, "2026-10-29", accn=accn_q3_26),
                ],
            ),
            "NetCashProvidedByUsedInOperatingActivities": (
                "USD",
                [
                    _qflow("2025-01-01", "2025-09-30", 13_588e6, "2025-10-30", accn=accn_q3_25),
                    _flow("2025-01-01", "2025-12-31", 16_813e6, "2026-02-12", accn=accn_fy_25),
                    _qflow("2026-01-01", "2026-06-30", 16_023e6, "2026-08-05", accn=accn_q2_26),
                    _qflow("2026-01-01", "2026-09-30", 27_420e6, "2026-10-29", accn=accn_q3_26),
                    _qflow("2025-01-01", "2025-09-30", 13_588e6, "2026-10-29", accn=accn_q3_26),
                ],
            ),
            "PaymentsToAcquireOtherPropertyPlantAndEquipment": (
                "USD",
                [
                    _qflow("2025-01-01", "2025-09-30", 5_294e6, "2025-10-30", accn=accn_q3_25),
                    _flow("2025-01-01", "2025-12-31", 7_841e6, "2026-02-12", accn=accn_fy_25),
                    _qflow("2026-01-01", "2026-06-30", 5_259e6, "2026-08-05", accn=accn_q2_26),
                    _qflow("2026-01-01", "2026-09-30", 8_437e6, "2026-10-29", accn=accn_q3_26),
                    _qflow("2025-01-01", "2025-09-30", 5_294e6, "2026-10-29", accn=accn_q3_26),
                ],
            ),
        }
    )

    facts = filter_fundamental_facts(companyfacts)
    periods, _ = extract_fundamental_periods(
        facts, "us_equity:LLY", date(2025, 1, 1), date(2026, 12, 31), accepted
    )
    by_key = {(p.period_type, p.fiscal_period_end): p for p in periods}

    fy25 = by_key[(FundamentalPeriodType.ANNUAL, date(2025, 12, 31))]
    assert fy25.capital_spending == pytest.approx(7_841e6)
    assert compute_period_metrics(fy25).free_cash_flow == pytest.approx(8_972e6)

    q3_26 = by_key[(FundamentalPeriodType.QUARTERLY, date(2026, 9, 30))]
    assert q3_26.capital_spending == pytest.approx(3_178e6)
    assert compute_period_metrics(q3_26).free_cash_flow == pytest.approx(8_219e6)

    ttm_q3_26 = by_key[(FundamentalPeriodType.TTM, date(2026, 9, 30))]
    assert ttm_q3_26.capital_spending == pytest.approx(10_984e6)
    assert compute_period_metrics(ttm_q3_26).free_cash_flow == pytest.approx(19_661e6)


def test_standard_capex_tag_takes_priority_over_other_ppe_when_both_exist() -> None:
    """Standard CapEx tag wins over PaymentsToAcquireOtherPropertyPlantAndEquipment."""
    accn_q1_25 = "0000000001-25-000010"
    accn_fy_25 = "0000000001-26-000020"
    accn_q1_26 = "0000000001-26-000030"
    accepted = {
        accn_q1_25: _utc("2025-05-01T13:00:00"),
        accn_fy_25: _utc("2026-02-15T13:00:00"),
        accn_q1_26: _utc("2026-05-01T13:00:00"),
    }
    companyfacts = _cf(
        {
            "Revenues": (
                "USD",
                [
                    _qflow("2025-01-01", "2025-03-31", 10_000e6, "2025-05-01", accn=accn_q1_25),
                    _flow("2025-01-01", "2025-12-31", 40_000e6, "2026-02-15", accn=accn_fy_25),
                    _qflow("2026-01-01", "2026-03-31", 11_000e6, "2026-05-01", accn=accn_q1_26),
                    _qflow("2025-01-01", "2025-03-31", 10_000e6, "2026-05-01", accn=accn_q1_26),
                ],
            ),
            "NetCashProvidedByUsedInOperatingActivities": (
                "USD",
                [
                    _qflow("2025-01-01", "2025-03-31", 3_000e6, "2025-05-01", accn=accn_q1_25),
                    _flow("2025-01-01", "2025-12-31", 12_000e6, "2026-02-15", accn=accn_fy_25),
                    _qflow("2026-01-01", "2026-03-31", 3_500e6, "2026-05-01", accn=accn_q1_26),
                    _qflow("2025-01-01", "2025-03-31", 3_000e6, "2026-05-01", accn=accn_q1_26),
                ],
            ),
            "PaymentsToAcquirePropertyPlantAndEquipment": (
                "USD",
                [
                    _qflow("2025-01-01", "2025-03-31", 1_000e6, "2025-05-01", accn=accn_q1_25),
                    _flow("2025-01-01", "2025-12-31", 4_000e6, "2026-02-15", accn=accn_fy_25),
                    _qflow("2026-01-01", "2026-03-31", 1_200e6, "2026-05-01", accn=accn_q1_26),
                    _qflow("2025-01-01", "2025-03-31", 1_000e6, "2026-05-01", accn=accn_q1_26),
                ],
            ),
            "PaymentsToAcquireOtherPropertyPlantAndEquipment": (
                "USD",
                [
                    _qflow("2025-01-01", "2025-03-31", 250e6, "2025-05-01", accn=accn_q1_25),
                    _flow("2025-01-01", "2025-12-31", 900e6, "2026-02-15", accn=accn_fy_25),
                    _qflow("2026-01-01", "2026-03-31", 300e6, "2026-05-01", accn=accn_q1_26),
                    _qflow("2025-01-01", "2025-03-31", 250e6, "2026-05-01", accn=accn_q1_26),
                ],
            ),
        }
    )

    facts = filter_fundamental_facts(companyfacts)
    periods, _ = extract_fundamental_periods(
        facts, "us_equity:ACME", date(2025, 1, 1), date(2026, 12, 31), accepted
    )
    by_key = {(p.period_type, p.fiscal_period_end): p for p in periods}

    assert by_key[(FundamentalPeriodType.ANNUAL, date(2025, 12, 31))].capital_spending == (
        pytest.approx(4_000e6)
    )
    assert by_key[(FundamentalPeriodType.QUARTERLY, date(2026, 3, 31))].capital_spending == (
        pytest.approx(1_200e6)
    )
    assert by_key[(FundamentalPeriodType.TTM, date(2026, 3, 31))].capital_spending == (
        pytest.approx(4_200e6)
    )


def test_discontinued_immaterial_short_term_investments_keeps_cash() -> None:
    """Discontinuing an immaterial (<5% of cash) short-term investments line preserves cash,
    while material (>=5% or zero-cash) prior holdings still blank cash until tagged."""
    accn_q3_25 = "0000059478-25-000100"
    accn_fy_25 = "0000059478-26-000020"
    accn_q3_26 = "0000059478-26-000108"
    accepted = {
        accn_q3_25: _utc("2025-10-30T13:00:00"),
        accn_fy_25: _utc("2026-02-18T13:00:00"),
        accn_q3_26: _utc("2026-10-29T13:00:00"),
    }
    lly_cf = _cf(
        {
            "Revenues": (
                "USD",
                [
                    _qflow("2025-07-01", "2025-09-30", 14_000e6, "2025-10-30", accn=accn_q3_25),
                    _flow("2025-01-01", "2025-12-31", 65_000e6, "2026-02-18", accn=accn_fy_25),
                    _qflow("2026-07-01", "2026-09-30", 18_000e6, "2026-10-29", accn=accn_q3_26),
                ],
            ),
            "CashAndCashEquivalentsAtCarryingValue": (
                "USD",
                [
                    _inst("2025-09-30", 3_500e6, "2025-10-30", form="10-Q", accn=accn_q3_25),
                    _inst("2025-12-31", 7_268e6, "2026-02-18", accn=accn_fy_25),
                    _inst("2026-09-30", 4_885e6, "2026-10-29", form="10-Q", accn=accn_q3_26),
                ],
            ),
            "ShortTermInvestments": (
                "USD",
                [_inst("2025-09-30", 121.6e6, "2025-10-30", form="10-Q", accn=accn_q3_25)],
            ),
        }
    )
    periods, _ = extract_fundamental_periods(
        filter_fundamental_facts(lly_cf), "LLY", date(2025, 1, 1), date(2026, 12, 31), accepted
    )
    by_key = {(p.period_type, p.fiscal_period_end): p for p in periods}
    assert by_key[
        (FundamentalPeriodType.ANNUAL, date(2025, 12, 31))
    ].cash_and_short_term_investments == pytest.approx(7_268e6)
    assert by_key[
        (FundamentalPeriodType.TTM, date(2025, 12, 31))
    ].cash_and_short_term_investments == pytest.approx(7_268e6)
    assert by_key[
        (FundamentalPeriodType.QUARTERLY, date(2026, 9, 30))
    ].cash_and_short_term_investments == pytest.approx(4_885e6)
    assert by_key[
        (FundamentalPeriodType.TTM, date(2026, 9, 30))
    ].cash_and_short_term_investments == pytest.approx(4_885e6)

    # Materiality boundary: 4.9% keeps cash; exact 5%, 5.1%, zero-cash, and negative-cash blank.
    for prior_st, curr_cash, expected in (
        (49e6, 1_000e6, 1_000e6),
        (50e6, 1_000e6, None),
        (51e6, 1_000e6, None),
        (10e6, 0.0, None),
        (10e6, -100e6, None),
    ):
        boundary_cf = _cf(
            {
                "Revenues": (
                    "USD",
                    [_flow("2025-01-01", "2025-12-31", 10_000e6, "2026-02-20", accn="k25")],
                ),
                "CashAndCashEquivalentsAtCarryingValue": (
                    "USD",
                    [_inst("2025-12-31", curr_cash, "2026-02-20", accn="k25")],
                ),
                "ShortTermInvestments": (
                    "USD",
                    [_inst("2025-09-30", prior_st, "2025-10-30", form="10-Q", accn="q3")],
                ),
            }
        )
        (ttm_row,) = _ttm_at(boundary_cf, date(2025, 12, 31))
        assert ttm_row.cash_and_short_term_investments == expected


def test_basic_shares_fallback_when_basic_equals_diluted_eps() -> None:
    """When a filer omits diluted share counts because basic == diluted EPS (e.g. XOM),
    Basic shares populate diluted_shares; real dilution and implausible counts stay None."""
    accn_fy_25 = "0000034088-26-000010"
    accn_q3_26 = "0002115436-26-000020"
    accepted = {
        accn_fy_25: _utc("2026-02-20T13:00:00"),
        accn_q3_26: _utc("2026-11-02T13:00:00"),
    }
    xom_cf = _cf(
        {
            "Revenues": (
                "USD",
                [
                    _flow("2025-01-01", "2025-12-31", 349_585e6, "2026-02-20", accn=accn_fy_25),
                    _qflow("2026-07-01", "2026-09-30", 105_000e6, "2026-11-02", accn=accn_q3_26),
                    _qflow("2026-01-01", "2026-09-30", 314_319e6, "2026-11-02", accn=accn_q3_26),
                    _qflow("2025-01-01", "2025-09-30", 267_274e6, "2026-11-02", accn=accn_q3_26),
                ],
            ),
            "EarningsPerShareBasic": (
                "USD/shares",
                [
                    _flow("2025-01-01", "2025-12-31", 7.84, "2026-02-20", accn=accn_fy_25),
                    _qflow("2026-07-01", "2026-09-30", 3.72, "2026-11-02", accn=accn_q3_26),
                    _qflow("2026-01-01", "2026-09-30", 8.18, "2026-11-02", accn=accn_q3_26),
                ],
            ),
            "EarningsPerShareDiluted": (
                "USD/shares",
                [
                    _flow("2025-01-01", "2025-12-31", 7.84, "2026-02-20", accn=accn_fy_25),
                    _qflow("2026-07-01", "2026-09-30", 3.72, "2026-11-02", accn=accn_q3_26),
                    _qflow("2026-01-01", "2026-09-30", 8.18, "2026-11-02", accn=accn_q3_26),
                ],
            ),
            "WeightedAverageNumberOfSharesOutstandingBasic": (
                "shares",
                [
                    _flow("2025-01-01", "2025-12-31", 4_305e6, "2026-02-20", accn=accn_fy_25),
                    _qflow("2026-07-01", "2026-09-30", 4_140e6, "2026-11-02", accn=accn_q3_26),
                    _qflow("2026-01-01", "2026-09-30", 4_172e6, "2026-11-02", accn=accn_q3_26),
                ],
            ),
        },
        cover_shares=[
            _inst("2026-01-31", 4_250e6, "2026-02-20", accn=accn_fy_25),
            _inst("2026-09-30", 4_079_222_444.0, "2026-11-02", form="10-Q", accn=accn_q3_26),
        ],
    )
    periods, _ = extract_fundamental_periods(
        filter_fundamental_facts(xom_cf), "XOM", date(2025, 1, 1), date(2026, 12, 31), accepted
    )
    by_key = {(p.period_type, p.fiscal_period_end): p for p in periods}
    assert by_key[(FundamentalPeriodType.ANNUAL, date(2025, 12, 31))].diluted_shares == (
        pytest.approx(4_305e6)
    )
    assert by_key[(FundamentalPeriodType.QUARTERLY, date(2026, 9, 30))].diluted_shares == (
        pytest.approx(4_140e6)
    )
    assert by_key[(FundamentalPeriodType.TTM, date(2026, 9, 30))].diluted_shares == (
        pytest.approx(4_140e6)
    )

    # Combined EarningsPerShareBasicAndDiluted tag also authorizes Basic share fallback.
    combined_cf = _cf(
        {
            "Revenues": ("USD", [_flow("2025-01-01", "2025-12-31", 50_000e6, "2026-02-20")]),
            "EarningsPerShareBasicAndDiluted": (
                "USD/shares",
                [_flow("2025-01-01", "2025-12-31", 4.50, "2026-02-20")],
            ),
            "WeightedAverageNumberOfSharesOutstandingBasic": (
                "shares",
                [_flow("2025-01-01", "2025-12-31", 900e6, "2026-02-20")],
            ),
        }
    )
    (combined_ttm,) = _ttm_at(combined_cf, date(2025, 12, 31))
    assert combined_ttm.diluted_shares == pytest.approx(900e6)

    # Real dilution, breakeven ($0.00), and penny-rounded positive EPS keep diluted_shares None.
    for basic_eps, diluted_eps in ((5.00, 4.85), (0.02, 0.01), (0.0, 0.0), (0.01, 0.01)):
        diluted_cf = _cf(
            {
                "Revenues": ("USD", [_flow("2025-01-01", "2025-12-31", 50_000e6, "2026-02-20")]),
                "EarningsPerShareBasic": (
                    "USD/shares",
                    [_flow("2025-01-01", "2025-12-31", basic_eps, "2026-02-20")],
                ),
                "EarningsPerShareDiluted": (
                    "USD/shares",
                    [_flow("2025-01-01", "2025-12-31", diluted_eps, "2026-02-20")],
                ),
                "WeightedAverageNumberOfSharesOutstandingBasic": (
                    "shares",
                    [_flow("2025-01-01", "2025-12-31", 900e6, "2026-02-20")],
                ),
            }
        )
        (diluted_ttm,) = _ttm_at(diluted_cf, date(2025, 12, 31))
        assert diluted_ttm.diluted_shares is None

    # Loss period with equal basic and diluted EPS (anti-dilutive) still authorizes Basic shares.
    loss_cf = _cf(
        {
            "Revenues": ("USD", [_flow("2025-01-01", "2025-12-31", 50_000e6, "2026-02-20")]),
            "EarningsPerShareBasic": (
                "USD/shares",
                [_flow("2025-01-01", "2025-12-31", -1.50, "2026-02-20")],
            ),
            "EarningsPerShareDiluted": (
                "USD/shares",
                [_flow("2025-01-01", "2025-12-31", -1.50, "2026-02-20")],
            ),
            "WeightedAverageNumberOfSharesOutstandingBasic": (
                "shares",
                [_flow("2025-01-01", "2025-12-31", 900e6, "2026-02-20")],
            ),
        }
    )
    (loss_ttm,) = _ttm_at(loss_cf, date(2025, 12, 31))
    assert loss_ttm.diluted_shares == pytest.approx(900e6)

    # Combined tag cannot override disagreeing separate EPS tags, nor can ambiguous multi-entry EPS.
    for extra_facts in (
        {
            "EarningsPerShareBasicAndDiluted": (
                "USD/shares",
                [_flow("2025-01-01", "2025-12-31", 0.05, "2026-02-20")],
            ),
            "EarningsPerShareBasic": (
                "USD/shares",
                [_flow("2025-01-01", "2025-12-31", 5.00, "2026-02-20")],
            ),
            "EarningsPerShareDiluted": (
                "USD/shares",
                [_flow("2025-01-01", "2025-12-31", 4.50, "2026-02-20")],
            ),
        },
        {
            "EarningsPerShareBasic": (
                "USD/shares",
                [
                    _flow("2025-01-01", "2025-12-31", 5.00, "2026-02-20"),
                    _flow("2025-01-01", "2025-12-31", 2.00, "2026-02-20"),
                ],
            ),
            "EarningsPerShareDiluted": (
                "USD/shares",
                [
                    _flow("2025-01-01", "2025-12-31", 5.00, "2026-02-20"),
                    _flow("2025-01-01", "2025-12-31", 1.50, "2026-02-20"),
                ],
            ),
        },
    ):
        conflict_cf = _cf(
            {
                "Revenues": ("USD", [_flow("2025-01-01", "2025-12-31", 50_000e6, "2026-02-20")]),
                **extra_facts,
                "WeightedAverageNumberOfSharesOutstandingBasic": (
                    "shares",
                    [_flow("2025-01-01", "2025-12-31", 900e6, "2026-02-20")],
                ),
            }
        )
        (conflict_ttm,) = _ttm_at(conflict_cf, date(2025, 12, 31))
        assert conflict_ttm.diluted_shares is None

    # PIT monotonicity: a later comparative filing adding diluted shares never erases T1 Basic.
    pit_acc = {
        "k24": _utc("2025-02-20T13:00:00"),
        "k25": _utc("2026-02-20T13:00:00"),
    }
    pit_cf = _cf(
        {
            "Revenues": (
                "USD",
                [
                    _flow("2024-01-01", "2024-12-31", 340_000e6, "2025-02-20", accn="k24"),
                    _flow("2025-01-01", "2025-12-31", 350_000e6, "2026-02-20", accn="k25"),
                ],
            ),
            "EarningsPerShareBasic": (
                "USD/shares",
                [_flow("2024-01-01", "2024-12-31", 7.80, "2025-02-20", accn="k24")],
            ),
            "EarningsPerShareDiluted": (
                "USD/shares",
                [_flow("2024-01-01", "2024-12-31", 7.80, "2025-02-20", accn="k24")],
            ),
            "WeightedAverageNumberOfSharesOutstandingBasic": (
                "shares",
                [_flow("2024-01-01", "2024-12-31", 4_300e6, "2025-02-20", accn="k24")],
            ),
            "WeightedAverageNumberOfDilutedSharesOutstanding": (
                "shares",
                [
                    _flow("2024-01-01", "2024-12-31", 4_305e6, "2026-02-20", accn="k25"),
                    _flow("2025-01-01", "2025-12-31", 4_250e6, "2026-02-20", accn="k25"),
                ],
            ),
        }
    )
    pit_periods, _ = extract_fundamental_periods(
        filter_fundamental_facts(pit_cf), "XOM", date(2024, 1, 1), date(2026, 12, 31), pit_acc
    )
    fy24_rows = [
        (p.filing_date, p.diluted_shares)
        for p in pit_periods
        if p.period_type is FundamentalPeriodType.ANNUAL
        and p.fiscal_period_end == date(2024, 12, 31)
    ]
    assert fy24_rows == [(date(2025, 2, 20), pytest.approx(4_300e6))]

    # Direct diluted shares tag wins over Basic shares when both are present.
    both_cf = _cf(
        {
            "Revenues": ("USD", [_flow("2025-01-01", "2025-12-31", 50_000e6, "2026-02-20")]),
            "EarningsPerShareBasic": (
                "USD/shares",
                [_flow("2025-01-01", "2025-12-31", 5.00, "2026-02-20")],
            ),
            "EarningsPerShareDiluted": (
                "USD/shares",
                [_flow("2025-01-01", "2025-12-31", 5.00, "2026-02-20")],
            ),
            "WeightedAverageNumberOfSharesOutstandingBasic": (
                "shares",
                [_flow("2025-01-01", "2025-12-31", 900e6, "2026-02-20")],
            ),
            "WeightedAverageNumberOfDilutedSharesOutstanding": (
                "shares",
                [_flow("2025-01-01", "2025-12-31", 920e6, "2026-02-20")],
            ),
        }
    )
    (both_ttm,) = _ttm_at(both_cf, date(2025, 12, 31))
    assert both_ttm.diluted_shares == pytest.approx(920e6)

    # Implausible 1,000x unit-scale Basic share count is still rejected against cover shares.
    bad_scale_cf = _cf(
        {
            "Revenues": ("USD", [_flow("2025-01-01", "2025-12-31", 50_000e6, "2026-02-20")]),
            "EarningsPerShareBasic": (
                "USD/shares",
                [_flow("2025-01-01", "2025-12-31", 5.00, "2026-02-20")],
            ),
            "EarningsPerShareDiluted": (
                "USD/shares",
                [_flow("2025-01-01", "2025-12-31", 5.00, "2026-02-20")],
            ),
            "WeightedAverageNumberOfSharesOutstandingBasic": (
                "shares",
                [_flow("2025-01-01", "2025-12-31", 900e3, "2026-02-20")],
            ),
        },
        cover_shares=[_inst("2026-01-31", 900e6, "2026-02-20")],
    )
    (bad_scale_ttm,) = _ttm_at(bad_scale_cf, date(2025, 12, 31))
    assert bad_scale_ttm.diluted_shares is None


@pytest.mark.parametrize(
    ("raw_ratio", "expected"),
    [
        # Common canonical forward splits (AAPL, AMZN, GOOGL, NVDA, TSLA, WMT, KO, PCAR, CMG, ORLY)
        (2.002, 2.0),
        (2.991, 3.0),
        (4.01, 4.0),
        (4.98, 5.0),
        (7.02, 7.0),
        (10.03, 10.0),
        (15.05, 15.0),
        (19.95, 20.0),
        (49.8, 50.0),
        (1.504, 1.5),
        (1.335, 4.0 / 3.0),
        (2.502, 2.5),
        # HEICO 5-for-4 splits and near-1.25 stock dividends snap cleanly to 1.25.
        (1.25001, 1.25),
        (1.2561, 1.25),
        (1.25903, 1.25),
        (1.26191, 1.25),
        (1.2598, 1.25),
        (1.25117, 1.25),
        # Canonical reverse splits (DD/DUK 1:3, GE 1:8, C 1:10).
        (1.0 / 3.005, 1.0 / 3.0),
        (0.1252, 0.125),
        (0.0998, 0.1),
        (0.501, 0.5),
        (0.752, 0.75),
        # Non-canonical ratios (including 1.81798 and high-range arbitrary floats) are refused.
        (1.81798, None),
        (1.0 / 1.81798, None),
        (1.42, None),
        (2.37, None),
        (67.43, None),
        (1.0 / 67.43, None),
        (0.0, None),
        (-2.0, None),
        (math.inf, None),
        (math.nan, None),
    ],
)
def test_snap_split_ratio_accepts_only_canonical_fractions(
    raw_ratio: float, expected: float | None
) -> None:
    snapped = _snap_split_ratio(raw_ratio)
    if expected is None:
        assert snapped is None
    else:
        assert snapped == pytest.approx(expected, rel=1e-12)


def test_eps_confirms_split_requires_eps_in_both_filings() -> None:
    span = ("f1", "f2", "2018-01-01", "2018-12-31")
    # Missing EPS on either or both sides must refuse.
    assert _eps_confirms_split({}, span, 2.0) is False
    assert _eps_confirms_split({("f1", "2018-01-01", "2018-12-31"): 10.0}, span, 2.0) is False
    assert _eps_confirms_split({("f2", "2018-01-01", "2018-12-31"): 5.0}, span, 2.0) is False
    # Tiny pre-split EPS, zero post-split EPS, or sign flip must refuse.
    assert (
        _eps_confirms_split(
            {("f1", "2018-01-01", "2018-12-31"): 0.02, ("f2", "2018-01-01", "2018-12-31"): 0.01},
            span,
            2.0,
        )
        is False
    )
    assert (
        _eps_confirms_split(
            {("f1", "2018-01-01", "2018-12-31"): 2.0, ("f2", "2018-01-01", "2018-12-31"): 0.0},
            span,
            2.0,
        )
        is False
    )
    assert (
        _eps_confirms_split(
            {("f1", "2018-01-01", "2018-12-31"): 2.0, ("f2", "2018-01-01", "2018-12-31"): -1.0},
            span,
            2.0,
        )
        is False
    )
    # Matching EPS drop confirms both forward and reverse splits.
    assert (
        _eps_confirms_split(
            {("f1", "2018-01-01", "2018-12-31"): 10.0, ("f2", "2018-01-01", "2018-12-31"): 5.0},
            span,
            2.0,
        )
        is True
    )
    assert (
        _eps_confirms_split(
            {("f1", "2018-01-01", "2018-12-31"): 1.0, ("f2", "2018-01-01", "2018-12-31"): 3.0},
            span,
            1.0 / 3.0,
        )
        is True
    )


def test_berkshire_nov_2019_transition_refuses_phantom_split(tmp_path: Path) -> None:
    """BRK-B Nov 2019 1.81798x share jump without comparative EPS emits no split."""
    acc = {
        "k17": _utc("2018-02-26T21:00:00"),
        "k18": _utc("2019-02-25T21:00:00"),
        "q3_19": _utc("2019-11-04T21:00:00"),
    }
    cf = _cf(
        {
            "NetIncomeLoss": (
                "USD",
                [
                    _flow("2017-01-01", "2017-12-31", 44_940e6, "2018-02-26", accn="k17"),
                    _flow("2018-01-01", "2018-12-31", 4_021e6, "2019-02-25", accn="k18"),
                ],
            ),
            "WeightedAverageNumberOfDilutedSharesOutstanding": (
                "shares",
                [
                    _flow("2017-01-01", "2017-12-31", 2_466_919_092.0, "2018-02-26", accn="k17"),
                    _flow("2018-01-01", "2018-12-31", 2_465_688_300.0, "2019-02-25", accn="k18"),
                    # Nov 2019 filing shifts comparative basis by 1.81798x with no EPS on same span.
                    _flow("2018-01-01", "2018-12-31", 4_482_572_014.0, "2019-11-04", accn="q3_19"),
                ],
            ),
            "EarningsPerShareDiluted": (
                "USD/shares",
                [
                    _flow("2017-01-01", "2017-12-31", 18.22, "2018-02-26", accn="k17"),
                    _flow("2018-01-01", "2018-12-31", 1.63, "2019-02-25", accn="k18"),
                ],
            ),
        }
    )
    facts = filter_fundamental_facts(cf)
    periods, splits = extract_fundamental_periods(
        facts, "BRK-B", date(2017, 1, 1), date(2020, 1, 1), acc
    )
    assert splits == ()
    store = SecFundamentalsStore(tmp_path / "sec_fundamentals")
    store.write("BRK-B", periods, splits)
    annual = store.read_periods(
        "BRK-B", period_type=FundamentalPeriodType.ANNUAL, as_of=_utc("2020-01-01T00:00:00")
    )
    by_end = {p.fiscal_period_end: p for p in annual}
    assert by_end[date(2017, 12, 31)].diluted_eps == pytest.approx(18.22)
    assert by_end[date(2018, 12, 31)].diluted_eps == pytest.approx(1.63)
    assert by_end[date(2017, 12, 31)].diluted_shares == pytest.approx(2_466_919_092.0, rel=1e-4)
    assert by_end[date(2018, 12, 31)].diluted_shares == pytest.approx(2_465_688_300.0, rel=1e-4)
    assert by_end[date(2017, 12, 31)].split_basis_verified is True
    assert by_end[date(2018, 12, 31)].split_basis_verified is True


def test_canonical_ratio_share_jump_refused_without_comparative_eps() -> None:
    """Even an exact 2x share-count jump is refused when EPS is missing on one filing."""
    acc = {
        "k18": _utc("2019-02-25T21:00:00"),
        "k19": _utc("2020-02-24T21:00:00"),
    }
    cf = _cf(
        {
            "WeightedAverageNumberOfDilutedSharesOutstanding": (
                "shares",
                [
                    _flow("2018-01-01", "2018-12-31", 1_000e6, "2019-02-25", accn="k18"),
                    _flow("2018-01-01", "2018-12-31", 2_000e6, "2020-02-24", accn="k19"),
                ],
            ),
            "EarningsPerShareDiluted": (
                "USD/shares",
                [_flow("2018-01-01", "2018-12-31", 4.00, "2019-02-25", accn="k18")],
            ),
        }
    )
    assert detect_split_events(filter_fundamental_facts(cf), acc) == ()


def test_heico_five_for_four_splits_snap_to_1_25() -> None:
    """Real 5-for-4 stock splits with ~0.7%-0.95% share drift snap cleanly to 1.25."""
    acc = {
        "k12": _utc("2012-12-20T21:00:00"),
        "q13": _utc("2013-08-29T21:00:00"),
        "k17": _utc("2017-12-20T21:00:00"),
        "q18a": _utc("2018-05-30T21:00:00"),
        "q18b": _utc("2018-12-20T21:00:00"),
        "k19": _utc("2019-12-20T21:00:00"),
    }
    cf = _cf(
        {
            "WeightedAverageNumberOfDilutedSharesOutstanding": (
                "shares",
                [
                    _flow("2011-11-01", "2012-10-31", 100_000_000.0, "2012-12-20", accn="k12"),
                    _flow("2011-11-01", "2012-10-31", 125_903_000.0, "2013-08-29", accn="q13"),
                    _flow("2016-11-01", "2017-10-31", 100_000_000.0, "2017-12-20", accn="k17"),
                    _flow("2016-11-01", "2017-10-31", 126_191_000.0, "2018-05-30", accn="q18a"),
                    _flow("2017-11-01", "2018-10-31", 100_000_000.0, "2018-12-20", accn="q18b"),
                    _flow("2017-11-01", "2018-10-31", 125_980_000.0, "2019-12-20", accn="k19"),
                ],
            ),
            "EarningsPerShareDiluted": (
                "USD/shares",
                [
                    _flow("2011-11-01", "2012-10-31", 2.00, "2012-12-20", accn="k12"),
                    _flow("2011-11-01", "2012-10-31", 1.60, "2013-08-29", accn="q13"),
                    _flow("2016-11-01", "2017-10-31", 2.50, "2017-12-20", accn="k17"),
                    _flow("2016-11-01", "2017-10-31", 2.00, "2018-05-30", accn="q18a"),
                    _flow("2017-11-01", "2018-10-31", 3.00, "2018-12-20", accn="q18b"),
                    _flow("2017-11-01", "2018-10-31", 2.40, "2019-12-20", accn="k19"),
                ],
            ),
        }
    )
    splits = detect_split_events(filter_fundamental_facts(cf), acc)
    assert [(s.split_filing_date, s.ratio) for s in splits] == [
        (date(2013, 8, 29), 1.25),
        (date(2018, 5, 30), 1.25),
        (date(2019, 12, 20), 1.25),
    ]


def test_unsnappable_split_edge_is_skipped_without_blocking_later_canonical_split() -> None:
    """An unsnappable ratio at an earlier filing does not prevent detecting a later 2:1 split."""
    acc = {
        "k18": _utc("2019-02-20T21:00:00"),
        "q19": _utc("2019-11-04T21:00:00"),
        "k20": _utc("2021-02-20T21:00:00"),
        "k21": _utc("2022-02-20T21:00:00"),
    }
    cf = _cf(
        {
            "WeightedAverageNumberOfDilutedSharesOutstanding": (
                "shares",
                [
                    _flow("2018-01-01", "2018-12-31", 100e6, "2019-02-20", accn="k18"),
                    _flow("2018-01-01", "2018-12-31", 181.798e6, "2019-11-04", accn="q19"),
                    _flow("2020-01-01", "2020-12-31", 100e6, "2021-02-20", accn="k20"),
                    _flow("2020-01-01", "2020-12-31", 200e6, "2022-02-20", accn="k21"),
                ],
            ),
            "EarningsPerShareDiluted": (
                "USD/shares",
                [
                    _flow("2018-01-01", "2018-12-31", 10.0, "2019-02-20", accn="k18"),
                    _flow("2018-01-01", "2018-12-31", 5.5, "2019-11-04", accn="q19"),
                    _flow("2020-01-01", "2020-12-31", 8.0, "2021-02-20", accn="k20"),
                    _flow("2020-01-01", "2020-12-31", 4.0, "2022-02-20", accn="k21"),
                ],
            ),
        }
    )
    splits = detect_split_events(filter_fundamental_facts(cf), acc)
    assert [(s.split_filing_date, s.ratio) for s in splits] == [(date(2022, 2, 20), 2.0)]
