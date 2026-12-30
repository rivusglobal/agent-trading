"""Regression tests for same-filing parent-equity derivation (SE_NCI - MinorityInterest)."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date, datetime, timezone
from typing import Protocol, cast

import pytest

from rivus.adapters.sec import xbrl_equity, xbrl_fundamentals, xbrl_job, xbrl_new_method
from rivus.adapters.sec.types import SecCompanyFacts, SecFactEntry
from rivus.core.market_data.fields.ingestion.sec.types import (
    FundamentalPeriodType,
    SecXbrlRecord,
)


class _XbrlBuilder(Protocol):
    def filter_us_gaap_facts(
        self, companyfacts: SecCompanyFacts
    ) -> dict[str, list[SecFactEntry]]: ...

    def build_period_record(
        self,
        facts: dict[str, list[SecFactEntry]],
        instrument_id: str,
        period_end: str,
        acceptance_by_accn: Mapping[str, datetime] = ...,
    ) -> SecXbrlRecord | None: ...

    def _period_values_with_refusals(
        self,
        facts: dict[str, list[SecFactEntry]],
        instrument_id: str,
        period_end: str,
        acceptance_by_accn: Mapping[str, datetime] = ...,
    ) -> tuple[dict[str, tuple[float, str, datetime]], dict[str, tuple[date, datetime]]]: ...


_NI = "NetIncomeLoss"
_SE = "StockholdersEquity"
_SE_NCI = "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"
_MI = "MinorityInterest"
_RNCI_EQ = "RedeemableNoncontrollingInterestEquityCarryingAmount"
_SHARES = "WeightedAverageNumberOfSharesOutstandingBasic"
_UTC = timezone.utc


def _entry(
    val: float,
    period: str | tuple[str, str],
    filed: str,
    accn: str,
    form: str = "10-Q",
) -> SecFactEntry:
    if isinstance(period, tuple):
        start, end = period
        return cast(
            SecFactEntry,
            {"val": val, "start": start, "end": end, "filed": filed, "form": form, "accn": accn},
        )
    return cast(
        SecFactEntry, {"val": val, "end": period, "filed": filed, "form": form, "accn": accn}
    )


def _companyfacts(
    usd_tags: dict[str, list[SecFactEntry]],
    shares: list[SecFactEntry] | None = None,
) -> SecCompanyFacts:
    us_gaap: dict[str, object] = {
        tag: {"units": {"USD": entries}} for tag, entries in usd_tags.items()
    }
    if shares is not None:
        us_gaap[_SHARES] = {"units": {"shares": shares}}
    return cast(SecCompanyFacts, {"facts": {"us-gaap": us_gaap}})


def _hood_facts() -> tuple[SecCompanyFacts, dict[str, datetime]]:
    """HOOD FY25 10-K through Q3 2026 10-Q: SE_NCI + non-zero MinorityInterest, no SE/ProfitLoss."""
    acc_fy25 = "0001783879-26-000023"
    acc_q1 = "0001783879-26-000062"
    acc_q2 = "0001783879-26-000114"
    acc_q3 = "0001783879-26-000167"
    acc_q1_25 = "0001783879-25-000145"
    acc_q2_25 = "0001783879-25-000251"
    acc_q3_25 = "0001783879-25-000310"

    acceptance_by_accn = {
        acc_q1_25: datetime(2025, 4, 30, 21, 37, 21, tzinfo=_UTC),
        acc_q2_25: datetime(2025, 7, 30, 21, 38, 16, tzinfo=_UTC),
        acc_q3_25: datetime(2025, 11, 5, 22, 36, 15, tzinfo=_UTC),
        acc_fy25: datetime(2026, 2, 18, 21, 5, 48, tzinfo=_UTC),
        acc_q1: datetime(2026, 4, 28, 21, 34, 36, tzinfo=_UTC),
        acc_q2: datetime(2026, 7, 29, 21, 35, 30, tzinfo=_UTC),
        acc_q3: datetime(2026, 10, 27, 21, 33, 28, tzinfo=_UTC),
    }

    usd_tags: dict[str, list[SecFactEntry]] = {
        _NI: [
            _entry(336e6, ("2025-01-01", "2025-03-31"), "2025-05-01", acc_q1_25),
            _entry(722e6, ("2025-01-01", "2025-06-30"), "2025-07-31", acc_q2_25),
            _entry(1_278e6, ("2025-01-01", "2025-09-30"), "2025-11-06", acc_q3_25),
            _entry(1_883e6, ("2025-01-01", "2025-12-31"), "2026-02-18", acc_fy25, "10-K"),
            _entry(336e6, ("2025-01-01", "2025-03-31"), "2026-04-29", acc_q1),
            _entry(350e6, ("2026-01-01", "2026-03-31"), "2026-04-29", acc_q1),
            _entry(722e6, ("2025-01-01", "2025-06-30"), "2026-07-30", acc_q2),
            _entry(911e6, ("2026-01-01", "2026-06-30"), "2026-07-30", acc_q2),
            _entry(1_278e6, ("2025-01-01", "2025-09-30"), "2026-10-28", acc_q3),
            _entry(1_379e6, ("2026-01-01", "2026-09-30"), "2026-10-28", acc_q3),
        ],
        _SE_NCI: [
            _entry(9_151e6, "2025-12-31", "2026-02-18", acc_fy25, "10-K"),
            _entry(9_151e6, "2025-12-31", "2026-04-29", acc_q1),
            _entry(9_688e6, "2026-03-31", "2026-04-29", acc_q1),
            _entry(9_151e6, "2025-12-31", "2026-07-30", acc_q2),
            _entry(9_541e6, "2026-06-30", "2026-07-30", acc_q2),
            _entry(9_151e6, "2025-12-31", "2026-10-28", acc_q3),
            _entry(10_078e6, "2026-09-30", "2026-10-28", acc_q3),
        ],
        _MI: [
            _entry(11e6, "2025-12-31", "2026-02-18", acc_fy25, "10-K"),
            _entry(11e6, "2025-12-31", "2026-04-29", acc_q1),
            _entry(369e6, "2026-03-31", "2026-04-29", acc_q1),
            _entry(11e6, "2025-12-31", "2026-07-30", acc_q2),
            _entry(61e6, "2026-06-30", "2026-07-30", acc_q2),
            _entry(11e6, "2025-12-31", "2026-10-28", acc_q3),
            _entry(77e6, "2026-09-30", "2026-10-28", acc_q3),
        ],
    }
    shares = [
        _entry(888.5e6, ("2025-01-01", "2025-12-31"), "2026-02-18", acc_fy25, "10-K"),
        _entry(895.0e6, ("2026-01-01", "2026-03-31"), "2026-04-29", acc_q1),
        _entry(897.0e6, ("2026-01-01", "2026-06-30"), "2026-07-30", acc_q2),
        _entry(899.0e6, ("2026-01-01", "2026-09-30"), "2026-10-28", acc_q3),
    ]
    return _companyfacts(usd_tags, shares), acceptance_by_accn


@pytest.mark.parametrize("mod", (xbrl_job, xbrl_new_method))
def test_hood_fy25_and_q1_to_q3_2026_parent_roe_and_derived_bvps(mod: _XbrlBuilder) -> None:
    cf, acceptance = _hood_facts()
    facts = mod.filter_us_gaap_facts(cf)

    expected = (
        ("2025-12-31", date(2026, 2, 18), 1_883e6 / 9_140e6, 9_140e6 / 888.5e6),
        ("2026-03-31", date(2026, 4, 29), 1_897e6 / 9_319e6, 9_319e6 / 895.0e6),
        ("2026-06-30", date(2026, 7, 30), 2_072e6 / 9_480e6, 9_480e6 / 897.0e6),
        ("2026-09-30", date(2026, 10, 28), 1_984e6 / 10_001e6, 10_001e6 / 899.0e6),
    )
    for period_end, expected_filed, expected_roe, expected_bvps in expected:
        rec = mod.build_period_record(facts, "us_equity:HOOD", period_end, acceptance)
        assert rec is not None
        assert rec.filing_date == expected_filed
        assert rec.roe == pytest.approx(expected_roe)
        assert rec.book_value_ps == pytest.approx(expected_bvps)


@pytest.mark.parametrize("mod", (xbrl_job, xbrl_new_method))
def test_csx_q3_2026_parent_equity_derivation(mod: _XbrlBuilder) -> None:
    acc_fy25 = "0000277948-26-000010"
    acc_q3_25 = "0000277948-25-000038"
    acc_q3_26 = "0000277948-26-000040"
    cf = _companyfacts(
        {
            _NI: [
                _entry(2_600e6, ("2025-01-01", "2025-09-30"), "2025-10-20", acc_q3_25),
                _entry(3_500e6, ("2025-01-01", "2025-12-31"), "2026-02-12", acc_fy25, "10-K"),
                _entry(2_600e6, ("2025-01-01", "2025-09-30"), "2026-10-21", acc_q3_26),
                _entry(2_861e6, ("2026-01-01", "2026-09-30"), "2026-10-21", acc_q3_26),
            ],
            _SE_NCI: [
                _entry(13_160e6, "2025-12-31", "2026-02-12", acc_fy25, "10-K"),
                _entry(14_382e6, "2026-09-30", "2026-10-21", acc_q3_26),
            ],
            _MI: [
                _entry(5e6, "2025-12-31", "2026-02-12", acc_fy25, "10-K"),
                _entry(6e6, "2026-09-30", "2026-10-21", acc_q3_26),
            ],
        },
        shares=[_entry(1_850e6, ("2026-07-01", "2026-09-30"), "2026-10-21", acc_q3_26)],
    )
    facts = mod.filter_us_gaap_facts(cf)
    rec = mod.build_period_record(facts, "us_equity:CSX", "2026-09-30")
    assert rec is not None
    assert rec.filing_date == date(2026, 10, 21)
    assert rec.roe == pytest.approx((2_861e6 + 3_500e6 - 2_600e6) / (14_382e6 - 6e6))
    assert rec.book_value_ps == pytest.approx((14_382e6 - 6e6) / 1_850e6)


@pytest.mark.parametrize("mod", (xbrl_job, xbrl_new_method))
def test_direct_stockholders_equity_takes_precedence_over_derived(mod: _XbrlBuilder) -> None:
    acc = "0001000001-26-000010"
    cf = _companyfacts(
        {
            _NI: [_entry(1_000e6, ("2025-01-01", "2025-12-31"), "2026-02-18", acc, "10-K")],
            _SE: [_entry(8_000e6, "2025-12-31", "2026-02-18", acc, "10-K")],
            _SE_NCI: [_entry(9_000e6, "2025-12-31", "2026-02-18", acc, "10-K")],
            _MI: [_entry(250e6, "2025-12-31", "2026-02-18", acc, "10-K")],
        }
    )
    facts = mod.filter_us_gaap_facts(cf)
    rec = mod.build_period_record(facts, "us_equity:PREF", "2025-12-31")
    assert rec is not None
    assert rec.roe == pytest.approx(1_000e6 / 8_000e6)


@pytest.mark.parametrize("mod", (xbrl_job, xbrl_new_method))
def test_cross_filing_minority_interest_is_refused(mod: _XbrlBuilder) -> None:
    acc_10k = "0001000002-26-000010"
    acc_10q = "0001000002-26-000020"
    # MinorityInterest for 2025-12-31 appears only in a different filing than SE_NCI.
    # Prior filing 2026-02-18 has SE_NCI + comparative 2024-12-31 MinorityInterest (so wholly-owned
    # is refused), while 2025-12-31 MinorityInterest only appears in the later 10-Q.
    cf = _companyfacts(
        {
            _NI: [_entry(1_000e6, ("2025-01-01", "2025-12-31"), "2026-02-18", acc_10k, "10-K")],
            _SE_NCI: [_entry(9_000e6, "2025-12-31", "2026-02-18", acc_10k, "10-K")],
            _MI: [
                _entry(50e6, "2024-12-31", "2026-02-18", acc_10k, "10-K"),
                _entry(75e6, "2025-12-31", "2026-05-01", acc_10q, "10-Q"),
            ],
        }
    )
    facts = mod.filter_us_gaap_facts(cf)
    rec = mod.build_period_record(facts, "us_equity:XFILE", "2025-12-31")
    assert rec is None or rec.roe is None


@pytest.mark.parametrize("mod", (xbrl_job, xbrl_new_method))
def test_negative_minority_interest_and_mezzanine_guards(mod: _XbrlBuilder) -> None:
    acc = "0001000003-26-000010"
    # Credit-balance NCI deficit (-$20M): SE_NCI = Parent + (-20M) => Parent = SE_NCI - (-20M).
    deficit_cf = _companyfacts(
        {
            _NI: [_entry(500e6, ("2025-01-01", "2025-12-31"), "2026-02-18", acc, "10-K")],
            _SE_NCI: [_entry(4_980e6, "2025-12-31", "2026-02-18", acc, "10-K")],
            _MI: [_entry(-20e6, "2025-12-31", "2026-02-18", acc, "10-K")],
        }
    )
    deficit_facts = mod.filter_us_gaap_facts(deficit_cf)
    deficit_rec = mod.build_period_record(deficit_facts, "us_equity:DEF", "2025-12-31")
    assert deficit_rec is not None
    assert deficit_rec.roe == pytest.approx(500e6 / 5_000e6)

    # Distinct mezzanine redeemable NCI ($400M) does not block subtracting permanent NCI ($20M).
    distinct_mezz_cf = _companyfacts(
        {
            _NI: [_entry(500e6, ("2025-01-01", "2025-12-31"), "2026-02-18", acc, "10-K")],
            _SE_NCI: [_entry(5_020e6, "2025-12-31", "2026-02-18", acc, "10-K")],
            _MI: [_entry(20e6, "2025-12-31", "2026-02-18", acc, "10-K")],
            _RNCI_EQ: [_entry(400e6, "2025-12-31", "2026-02-18", acc, "10-K")],
        }
    )
    distinct_facts = mod.filter_us_gaap_facts(distinct_mezz_cf)
    distinct_rec = mod.build_period_record(distinct_facts, "us_equity:MEZZOK", "2025-12-31")
    assert distinct_rec is not None
    assert distinct_rec.roe == pytest.approx(500e6 / 5_000e6)

    # Duplicated mezzanine amount in MinorityInterest ($400M == $400M) is refused to prevent
    # double-subtracting mezzanine equity that sits outside SE_NCI — including when a later
    # comparative 10-Q repeats SE_NCI and MinorityInterest without repeating the mezzanine tag.
    acc_comp = "0001000003-26-000020"
    dup_mezz_cf = _companyfacts(
        {
            _NI: [_entry(500e6, ("2025-01-01", "2025-12-31"), "2026-02-18", acc, "10-K")],
            _SE_NCI: [
                _entry(5_000e6, "2025-12-31", "2026-02-18", acc, "10-K"),
                _entry(5_000e6, "2025-12-31", "2026-05-01", acc_comp),
            ],
            _MI: [
                _entry(400e6, "2025-12-31", "2026-02-18", acc, "10-K"),
                _entry(400e6, "2025-12-31", "2026-05-01", acc_comp),
            ],
            _RNCI_EQ: [_entry(400e6, "2025-12-31", "2026-02-18", acc, "10-K")],
        }
    )
    dup_facts = mod.filter_us_gaap_facts(dup_mezz_cf)
    dup_rec = mod.build_period_record(dup_facts, "us_equity:MEZZDUP", "2025-12-31")
    assert dup_rec is None or dup_rec.roe is None

    # Ambiguous duplicate MinorityInterest values in the same filing are refused.
    ambig_cf = _companyfacts(
        {
            _NI: [_entry(500e6, ("2025-01-01", "2025-12-31"), "2026-02-18", acc, "10-K")],
            _SE_NCI: [_entry(5_000e6, "2025-12-31", "2026-02-18", acc, "10-K")],
            _MI: [
                _entry(20e6, "2025-12-31", "2026-02-18", acc, "10-K"),
                _entry(35e6, "2025-12-31", "2026-02-18", acc, "10-K"),
            ],
        }
    )
    ambig_facts = mod.filter_us_gaap_facts(ambig_cf)
    ambig_rec = mod.build_period_record(ambig_facts, "us_equity:AMBIG", "2025-12-31")
    assert ambig_rec is None or ambig_rec.roe is None


@pytest.mark.parametrize("mod", (xbrl_job, xbrl_new_method))
def test_pit_invariance_zero_derived_equity_subsequent_mezzanine_and_refusal(
    mod: _XbrlBuilder,
) -> None:
    acc_10k = "0001000004-26-000010"
    acc_later = "0001000004-27-000010"

    # A later comparative filing introducing direct StockholdersEquity must not displace an
    # earlier filing's derived parent equity (PIT invariance).
    pit_cf = _companyfacts(
        {
            _NI: [_entry(1_000e6, ("2025-01-01", "2025-12-31"), "2026-02-18", acc_10k, "10-K")],
            _SE_NCI: [_entry(9_151e6, "2025-12-31", "2026-02-18", acc_10k, "10-K")],
            _MI: [_entry(11e6, "2025-12-31", "2026-02-18", acc_10k, "10-K")],
            _SE: [_entry(9_140e6, "2025-12-31", "2027-02-18", acc_later, "10-K")],
        }
    )
    pit_rec = mod.build_period_record(
        mod.filter_us_gaap_facts(pit_cf), "us_equity:PIT", "2025-12-31"
    )
    assert pit_rec is not None
    assert pit_rec.filing_date == date(2026, 2, 18)
    assert pit_rec.roe == pytest.approx(1_000e6 / 9_140e6)

    # Zero derived parent equity (SE_NCI == MinorityInterest) is refused cleanly without div/0.
    zero_cf = _companyfacts(
        {
            _NI: [_entry(500e6, ("2025-01-01", "2025-12-31"), "2026-02-18", acc_10k, "10-K")],
            _SE_NCI: [_entry(100e6, "2025-12-31", "2026-02-18", acc_10k, "10-K")],
            _MI: [_entry(100e6, "2025-12-31", "2026-02-18", acc_10k, "10-K")],
        }
    )
    zero_rec = mod.build_period_record(
        mod.filter_us_gaap_facts(zero_cf), "us_equity:ZERO", "2025-12-31"
    )
    assert zero_rec is None or zero_rec.roe is None

    # A post-period-end subsequent-event mezzanine instant must not shift period_ends or drop flows.
    subseq_cf = _companyfacts(
        {
            _NI: [_entry(1_000e6, ("2025-01-01", "2025-12-31"), "2026-02-18", acc_10k, "10-K")],
            _SE: [_entry(8_000e6, "2025-12-31", "2026-02-18", acc_10k, "10-K")],
            _RNCI_EQ: [_entry(50e6, "2026-02-05", "2026-02-18", acc_10k, "10-K")],
        },
        shares=[_entry(100e6, ("2025-01-01", "2025-12-31"), "2026-02-18", acc_10k, "10-K")],
    )
    subseq_rec = mod.build_period_record(
        mod.filter_us_gaap_facts(subseq_cf), "us_equity:SUBSEQ", "2025-12-31"
    )
    assert subseq_rec is not None
    assert subseq_rec.roe == pytest.approx(1_000e6 / 8_000e6)
    assert subseq_rec.book_value_ps == pytest.approx(8_000e6 / 100e6)

    # Restated-year refusal is still recorded when SE_NCI == 0 and MinorityInterest < 0
    # (so derived parent equity is non-zero even though total equity is zero).
    acc_q1_25 = "0001000005-25-000010"
    acc_fy_25 = "0001000005-26-000010"
    acc_q1_26 = "0001000005-26-000020"
    ref_cf = _companyfacts(
        {
            _NI: [
                _entry(100e6, ("2025-01-01", "2025-03-31"), "2025-05-01", acc_q1_25),
                _entry(400e6, ("2025-01-01", "2025-12-31"), "2026-02-18", acc_fy_25, "10-K"),
                _entry(50e6, ("2025-01-01", "2025-03-31"), "2026-05-01", acc_q1_26),
                _entry(120e6, ("2026-01-01", "2026-03-31"), "2026-05-01", acc_q1_26),
            ],
            _SE_NCI: [_entry(0.0, "2026-03-31", "2026-05-01", acc_q1_26)],
            _MI: [_entry(-20e6, "2026-03-31", "2026-05-01", acc_q1_26)],
        }
    )
    ref_facts = mod.filter_us_gaap_facts(ref_cf)
    vals, refusals = mod._period_values_with_refusals(ref_facts, "us_equity:REFZERO", "2026-03-31")
    assert "roe" not in vals
    assert refusals["roe"][0] == date(2026, 5, 1)


def test_shared_xbrl_equity_helper_direct_derived_and_refusals() -> None:
    acc_10k = "0009000001-26-000010"
    acc_10q = "0009000001-26-000020"

    # Direct StockholdersEquity wins over same-filing derived SE_NCI - MinorityInterest.
    direct_facts: dict[str, list[SecFactEntry]] = {
        _SE: [_entry(2_400e6, "2025-12-31", "2026-02-20", acc_10k, "10-K")],
        _SE_NCI: [_entry(2_700e6, "2025-12-31", "2026-02-20", acc_10k, "10-K")],
        _MI: [_entry(150e6, "2025-12-31", "2026-02-20", acc_10k, "10-K")],
    }
    direct = xbrl_equity.parent_equity_for_period(direct_facts, "2025-12-31")
    assert direct is not None
    assert direct["val"] == pytest.approx(2_400e6)

    # Same-filing SE_NCI - MinorityInterest succeeds when direct StockholdersEquity is absent.
    derived_facts: dict[str, list[SecFactEntry]] = {
        _SE_NCI: [_entry(2_700e6, "2025-12-31", "2026-02-20", acc_10k, "10-K")],
        _MI: [_entry(150e6, "2025-12-31", "2026-02-20", acc_10k, "10-K")],
    }
    derived = xbrl_equity.derived_parent_equity_for_period(derived_facts, "2025-12-31")
    assert derived is not None
    assert derived["val"] == pytest.approx(2_550e6)
    parent = xbrl_equity.parent_equity_for_period(derived_facts, "2025-12-31")
    assert parent is not None
    assert parent["val"] == pytest.approx(2_550e6)

    # Missing MinorityInterest refuses derived_parent_equity_for_period outright.
    missing_mi_facts: dict[str, list[SecFactEntry]] = {
        _SE_NCI: [_entry(2_700e6, "2025-12-31", "2026-02-20", acc_10k, "10-K")],
    }
    assert xbrl_equity.derived_parent_equity_for_period(missing_mi_facts, "2025-12-31") is None

    # Missing MinorityInterest with income-statement NCI proof refuses unadjusted SE_NCI.
    missing_mi_with_nci: dict[str, list[SecFactEntry]] = {
        _SE_NCI: [_entry(2_700e6, "2025-12-31", "2026-02-20", acc_10k, "10-K")],
        _NI: [_entry(300e6, ("2025-01-01", "2025-12-31"), "2026-02-20", acc_10k, "10-K")],
        "ProfitLoss": [_entry(340e6, ("2025-01-01", "2025-12-31"), "2026-02-20", acc_10k, "10-K")],
    }
    assert xbrl_equity.derived_parent_equity_for_period(missing_mi_with_nci, "2025-12-31") is None
    assert xbrl_equity.parent_equity_for_period(missing_mi_with_nci, "2025-12-31") is None

    # Comparative-only MinorityInterest (only prior period end) is refused without subtracting
    # prior-year NCI or falling back to unadjusted SE_NCI.
    comparative_only: dict[str, list[SecFactEntry]] = {
        _SE_NCI: [
            _entry(2_700e6, "2025-12-31", "2026-02-20", acc_10k, "10-K"),
            _entry(2_700e6, "2025-12-31", "2026-05-05", acc_10q, "10-Q"),
        ],
        _MI: [_entry(120e6, "2024-12-31", "2026-02-20", acc_10k, "10-K")],
    }
    assert xbrl_equity.derived_parent_equity_for_period(comparative_only, "2025-12-31") is None
    assert xbrl_equity.parent_equity_for_period(comparative_only, "2025-12-31") is None


@pytest.mark.parametrize("mod", (xbrl_job, xbrl_new_method))
def test_bvps_uses_derived_equity_without_income_and_refuses_comparative_or_missing_mi(
    mod: _XbrlBuilder,
) -> None:
    acc = "0009000002-26-000010"
    shares = [_entry(50e6, ("2025-01-01", "2025-12-31"), "2026-02-20", acc, "10-K")]

    # Direct StockholdersEquity takes precedence over SE_NCI - MinorityInterest for BVPS.
    direct_cf = _companyfacts(
        {
            _SE: [_entry(1_000e6, "2025-12-31", "2026-02-20", acc, "10-K")],
            _SE_NCI: [_entry(1_250e6, "2025-12-31", "2026-02-20", acc, "10-K")],
            _MI: [_entry(100e6, "2025-12-31", "2026-02-20", acc, "10-K")],
        },
        shares=shares,
    )
    direct_rec = mod.build_period_record(
        mod.filter_us_gaap_facts(direct_cf), "us_equity:SYNDIR", "2025-12-31"
    )
    assert direct_rec is not None
    assert direct_rec.book_value_ps == pytest.approx(1_000e6 / 50e6)

    # Derived SE_NCI - MinorityInterest builds BVPS even when NetIncomeLoss is absent.
    derived_cf = _companyfacts(
        {
            _SE_NCI: [_entry(1_250e6, "2025-12-31", "2026-02-20", acc, "10-K")],
            _MI: [_entry(100e6, "2025-12-31", "2026-02-20", acc, "10-K")],
        },
        shares=shares,
    )
    derived_rec = mod.build_period_record(
        mod.filter_us_gaap_facts(derived_cf), "us_equity:SYNDER", "2025-12-31"
    )
    assert derived_rec is not None
    assert derived_rec.book_value_ps == pytest.approx(1_150e6 / 50e6)

    # Comparative-only non-zero MinorityInterest refuses BVPS instead of returning SE_NCI / shares.
    comp_cf = _companyfacts(
        {
            _NI: [_entry(180e6, ("2025-01-01", "2025-12-31"), "2026-02-20", acc, "10-K")],
            _SE_NCI: [_entry(1_250e6, "2025-12-31", "2026-02-20", acc, "10-K")],
            _MI: [_entry(100e6, "2024-12-31", "2026-02-20", acc, "10-K")],
        },
        shares=shares,
    )
    comp_rec = mod.build_period_record(
        mod.filter_us_gaap_facts(comp_cf), "us_equity:SYNCOMP", "2025-12-31"
    )
    assert comp_rec is not None
    assert comp_rec.roe is None
    assert comp_rec.book_value_ps is None

    # Missing MinorityInterest with duplicated mezzanine / ambiguous NCI also refuses BVPS.
    mezz_dup_cf = _companyfacts(
        {
            _SE_NCI: [_entry(1_250e6, "2025-12-31", "2026-02-20", acc, "10-K")],
            _MI: [_entry(200e6, "2025-12-31", "2026-02-20", acc, "10-K")],
            _RNCI_EQ: [_entry(200e6, "2025-12-31", "2026-02-20", acc, "10-K")],
        },
        shares=shares,
    )
    mezz_rec = mod.build_period_record(
        mod.filter_us_gaap_facts(mezz_dup_cf), "us_equity:SYNMEZZ", "2025-12-31"
    )
    assert mezz_rec is not None
    assert mezz_rec.book_value_ps is None


def test_fundamentals_balance_sheet_equity_direct_derived_and_refusals() -> None:
    acc_10k = "0009000003-26-000010"
    acc_10q = "0009000003-26-000020"
    acc_later_10k = "0009000003-27-000010"

    def _annual_equity(cf: SecCompanyFacts) -> float | None:
        facts = xbrl_fundamentals.filter_fundamental_facts(cf)
        periods, _ = xbrl_fundamentals.extract_fundamental_periods(
            facts, "us_equity:SYN", date(2025, 1, 1), date(2026, 12, 31)
        )
        annual = next(
            p
            for p in periods
            if p.period_type is FundamentalPeriodType.ANNUAL
            and p.fiscal_period_end == date(2025, 12, 31)
        )
        return annual.equity

    # 1. Direct StockholdersEquity wins over SE_NCI - MinorityInterest.
    direct_cf = _companyfacts(
        {
            _NI: [_entry(300e6, ("2025-01-01", "2025-12-31"), "2026-02-20", acc_10k, "10-K")],
            "Assets": [_entry(5_000e6, "2025-12-31", "2026-02-20", acc_10k, "10-K")],
            _SE: [_entry(2_000e6, "2025-12-31", "2026-02-20", acc_10k, "10-K")],
            _SE_NCI: [_entry(2_300e6, "2025-12-31", "2026-02-20", acc_10k, "10-K")],
            _MI: [_entry(250e6, "2025-12-31", "2026-02-20", acc_10k, "10-K")],
        }
    )
    assert _annual_equity(direct_cf) == pytest.approx(2_000e6)

    # 2. Derived SE_NCI - MinorityInterest (both positive NCI and negative credit-balance deficit)
    # and PIT invariance when a later 10-K adds direct StockholdersEquity.
    derived_cf = _companyfacts(
        {
            _NI: [_entry(300e6, ("2025-01-01", "2025-12-31"), "2026-02-20", acc_10k, "10-K")],
            "Assets": [_entry(5_000e6, "2025-12-31", "2026-02-20", acc_10k, "10-K")],
            _SE_NCI: [_entry(2_300e6, "2025-12-31", "2026-02-20", acc_10k, "10-K")],
            _MI: [_entry(250e6, "2025-12-31", "2026-02-20", acc_10k, "10-K")],
            _SE: [_entry(1_900e6, "2025-12-31", "2027-02-20", acc_later_10k, "10-K")],
        }
    )
    assert _annual_equity(derived_cf) == pytest.approx(2_050e6)

    deficit_cf = _companyfacts(
        {
            _NI: [_entry(300e6, ("2025-01-01", "2025-12-31"), "2026-02-20", acc_10k, "10-K")],
            "Assets": [_entry(5_000e6, "2025-12-31", "2026-02-20", acc_10k, "10-K")],
            _SE_NCI: [_entry(2_300e6, "2025-12-31", "2026-02-20", acc_10k, "10-K")],
            _MI: [_entry(-40e6, "2025-12-31", "2026-02-20", acc_10k, "10-K")],
        }
    )
    assert _annual_equity(deficit_cf) == pytest.approx(2_340e6)

    # 3. Comparative-only MinorityInterest is refused even if a later 10-Q repeats SE_NCI alone.
    comp_cf = _companyfacts(
        {
            _NI: [_entry(300e6, ("2025-01-01", "2025-12-31"), "2026-02-20", acc_10k, "10-K")],
            "Assets": [_entry(5_000e6, "2025-12-31", "2026-02-20", acc_10k, "10-K")],
            _SE_NCI: [
                _entry(2_300e6, "2025-12-31", "2026-02-20", acc_10k, "10-K"),
                _entry(2_300e6, "2025-12-31", "2026-05-05", acc_10q, "10-Q"),
            ],
            _MI: [_entry(250e6, "2024-12-31", "2026-02-20", acc_10k, "10-K")],
        }
    )
    assert _annual_equity(comp_cf) is None

    # 4. Missing MinorityInterest when NetIncomeLoss != ProfitLoss is refused.
    missing_mi_cf = _companyfacts(
        {
            _NI: [_entry(300e6, ("2025-01-01", "2025-12-31"), "2026-02-20", acc_10k, "10-K")],
            "ProfitLoss": [
                _entry(345e6, ("2025-01-01", "2025-12-31"), "2026-02-20", acc_10k, "10-K")
            ],
            "Assets": [_entry(5_000e6, "2025-12-31", "2026-02-20", acc_10k, "10-K")],
            _SE_NCI: [_entry(2_300e6, "2025-12-31", "2026-02-20", acc_10k, "10-K")],
        }
    )
    assert _annual_equity(missing_mi_cf) is None

    # 5. Wholly-owned SE_NCI (no NCI anywhere) is preserved.
    wholly_owned_cf = _companyfacts(
        {
            _NI: [_entry(300e6, ("2025-01-01", "2025-12-31"), "2026-02-20", acc_10k, "10-K")],
            "Assets": [_entry(5_000e6, "2025-12-31", "2026-02-20", acc_10k, "10-K")],
            _SE_NCI: [_entry(2_300e6, "2025-12-31", "2026-02-20", acc_10k, "10-K")],
        }
    )
    assert _annual_equity(wholly_owned_cf) == pytest.approx(2_300e6)
