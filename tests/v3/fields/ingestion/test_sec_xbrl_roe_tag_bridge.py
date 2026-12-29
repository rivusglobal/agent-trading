"""Regression tests for zero-NCI ``NetIncomeLoss`` <-> ``ProfitLoss`` ROE tag bridging."""

from __future__ import annotations

from datetime import date
from typing import cast

import pytest

from rivus.adapters.sec import xbrl_new_method
from rivus.adapters.sec.types import SecCompanyFacts, SecFactEntry

_NI = "NetIncomeLoss"
_PL = "ProfitLoss"
_SE = "StockholdersEquity"
_SE_NCI = "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"
_MI = "MinorityInterest"
_NCI_INC = "NetIncomeLossAttributableToNoncontrollingInterest"
_RNCI_INC = "NetIncomeLossAttributableToRedeemableNoncontrollingInterest"
_NRNCI_INC = "NetIncomeLossAttributableToNonredeemableNoncontrollingInterest"
_SHARES = "WeightedAverageNumberOfSharesOutstandingBasic"


def _entry(
    val: float,
    end: str,
    filed: str,
    *,
    start: str | None = None,
    form: str = "10-Q",
) -> SecFactEntry:
    row: dict[str, object] = {
        "val": val,
        "end": end,
        "filed": filed,
        "form": form,
        "accn": f"0001001250-{filed.replace('-', '')}",
    }
    if start is not None:
        row["start"] = start
    return cast(SecFactEntry, row)


def _companyfacts(usd_tags: dict[str, list[SecFactEntry]]) -> SecCompanyFacts:
    us_gaap: dict[str, object] = {
        tag: {"units": {"USD": entries}} for tag, entries in usd_tags.items()
    }
    us_gaap[_SHARES] = {
        "units": {
            "shares": [
                _entry(363e6, "2026-09-30", "2026-11-02", start="2026-07-01"),
            ]
        }
    }
    return cast(SecCompanyFacts, {"facts": {"us-gaap": us_gaap}})


def _el_base_tags() -> dict[str, list[SecFactEntry]]:
    """Estee Lauder FY26 10-K (ProfitLoss/SE_NCI) + Q1 FY27 10-Q (NetIncomeLoss/SE), zero NCI."""
    return {
        _PL: [
            _entry(409e6, "2024-06-30", "2026-08-19", start="2023-07-01", form="10-K"),
            _entry(-1_133e6, "2025-06-30", "2026-08-19", start="2024-07-01", form="10-K"),
            _entry(182e6, "2026-06-30", "2026-08-19", start="2025-07-01", form="10-K"),
        ],
        _NI: [
            _entry(47e6, "2025-09-30", "2025-10-30", start="2025-07-01"),
            _entry(47e6, "2025-09-30", "2026-11-02", start="2025-07-01"),
            _entry(233e6, "2026-09-30", "2026-11-02", start="2026-07-01"),
        ],
        _SE_NCI: [
            _entry(5_314e6, "2024-06-30", "2026-08-19", form="10-K"),
            _entry(3_865e6, "2025-06-30", "2026-08-19", form="10-K"),
            _entry(3_806e6, "2026-06-30", "2026-08-19", form="10-K"),
        ],
        _SE: [
            _entry(3_890e6, "2025-09-30", "2025-10-30"),
            _entry(3_806e6, "2026-06-30", "2026-11-02"),
            _entry(4_038e6, "2026-09-30", "2026-11-02"),
        ],
        # FY26 and FY25 redeemable NCI income are $0; 2-year-old comparative FY24 was $19M.
        _RNCI_INC: [
            _entry(19e6, "2024-06-30", "2026-08-19", start="2023-07-01", form="10-K"),
            _entry(0.0, "2025-06-30", "2026-08-19", start="2024-07-01", form="10-K"),
            _entry(0.0, "2026-06-30", "2026-08-19", start="2025-07-01", form="10-K"),
        ],
    }


def test_el_zero_nci_profit_loss_to_net_income_bridge_builds_exact_ttm_roe() -> None:
    facts = xbrl_new_method.filter_us_gaap_facts(_companyfacts(_el_base_tags()))
    rec = xbrl_new_method.build_period_record(facts, "us_equity:EL", "2026-09-30")
    assert rec is not None
    assert rec.filing_date == date(2026, 11, 2)
    assert rec.roe == pytest.approx((233e6 + 182e6 - 47e6) / 4_038e6)

    # Reverse direction: NetIncomeLoss in FY26 10-K bridged to ProfitLoss in Q1 FY27 10-Q.
    reverse_tags: dict[str, list[SecFactEntry]] = {
        _NI: [_entry(182e6, "2026-06-30", "2026-08-19", start="2025-07-01", form="10-K")],
        _PL: [
            _entry(47e6, "2025-09-30", "2025-10-30", start="2025-07-01"),
            _entry(47e6, "2025-09-30", "2026-11-02", start="2025-07-01"),
            _entry(233e6, "2026-09-30", "2026-11-02", start="2026-07-01"),
        ],
        _SE: [_entry(3_806e6, "2026-06-30", "2026-08-19", form="10-K")],
        _SE_NCI: [
            _entry(3_806e6, "2026-06-30", "2026-11-02"),
            _entry(4_038e6, "2026-09-30", "2026-11-02"),
        ],
    }
    rev_facts = xbrl_new_method.filter_us_gaap_facts(_companyfacts(reverse_tags))
    rev_rec = xbrl_new_method.build_period_record(rev_facts, "us_equity:REV", "2026-09-30")
    assert rev_rec is not None
    assert rev_rec.roe == pytest.approx((233e6 + 182e6 - 47e6) / 4_038e6)


@pytest.mark.parametrize(
    ("case_id", "nci_patch"),
    (
        (
            "minority_interest_current",
            {_MI: [_entry(25e6, "2026-09-30", "2026-11-02")]},
        ),
        (
            "minority_interest_fy_end",
            {_MI: [_entry(25e6, "2026-06-30", "2026-08-19", form="10-K")]},
        ),
        (
            "minority_interest_opening_midyear_buyout",
            {
                _MI: [
                    _entry(25e6, "2025-06-30", "2026-08-19", form="10-K"),
                    _entry(0.0, "2026-06-30", "2026-08-19", form="10-K"),
                ]
            },
        ),
        (
            "equity_mismatch_at_fy_end",
            {
                _SE: [
                    _entry(3_890e6, "2025-09-30", "2025-10-30"),
                    _entry(3_750e6, "2026-06-30", "2026-11-02"),
                    _entry(4_038e6, "2026-09-30", "2026-11-02"),
                ]
            },
        ),
        (
            "nci_income_tag_nonzero",
            {_NCI_INC: [_entry(5e6, "2026-06-30", "2026-08-19", start="2025-07-01", form="10-K")]},
        ),
        (
            "redeemable_nci_income_tag_nonzero",
            {
                _RNCI_INC: [
                    _entry(5e6, "2026-06-30", "2026-08-19", start="2025-07-01", form="10-K"),
                ]
            },
        ),
        (
            "nonredeemable_nci_income_tag_nonzero",
            {
                _NRNCI_INC: [
                    _entry(5e6, "2026-06-30", "2026-08-19", start="2025-07-01", form="10-K"),
                ]
            },
        ),
        (
            "midyear_fy_nci_bought_out_before_fy_end",
            {
                _MI: [
                    _entry(200e6, "2025-12-31", "2026-02-05"),
                    _entry(0.0, "2026-06-30", "2026-08-19", form="10-K"),
                ]
            },
        ),
        (
            "ten_k_off_calendar_quarter_nci_income",
            {
                _NCI_INC: [
                    _entry(5e6, "2025-12-31", "2026-08-19", start="2025-10-01", form="10-K"),
                ]
            },
        ),
        (
            "calendar_drift_1d_prior_quarter_nci",
            {
                _MI: [_entry(25e6, "2025-09-29", "2025-10-30")],
            },
        ),
        (
            "duplicate_same_filing_minority_interest_zero_before_nonzero",
            {
                _MI: [
                    _entry(0.0, "2026-06-30", "2026-08-19", form="10-K"),
                    _entry(25e6, "2026-06-30", "2026-08-19", form="10-K"),
                ]
            },
        ),
    ),
)
def test_nonzero_nci_refuses_income_tag_bridge(
    case_id: str, nci_patch: dict[str, list[SecFactEntry]]
) -> None:
    tags = {**_el_base_tags(), **nci_patch}
    facts = xbrl_new_method.filter_us_gaap_facts(_companyfacts(tags))
    rec = xbrl_new_method.build_period_record(facts, f"us_equity:{case_id}", "2026-09-30")
    assert rec is None or rec.roe is None


def test_bridge_refuses_midyear_ytd_nci_late_equity_nci_and_unverified_equity_switch() -> None:
    ytd_tags: dict[str, list[SecFactEntry]] = {
        _PL: [_entry(182e6, "2026-06-30", "2026-08-19", start="2025-07-01", form="10-K")],
        _NI: [
            _entry(298e6, "2026-03-31", "2026-05-01", start="2025-07-01"),
            _entry(298e6, "2026-03-31", "2027-05-01", start="2025-07-01"),
            _entry(350e6, "2027-03-31", "2027-05-01", start="2026-07-01"),
        ],
        _SE_NCI: [_entry(3_806e6, "2026-06-30", "2026-08-19", form="10-K")],
        _SE: [
            _entry(3_806e6, "2026-06-30", "2027-05-01"),
            _entry(4_100e6, "2027-03-31", "2027-05-01"),
        ],
        _MI: [_entry(200e6, "2026-12-31", "2027-02-05")],
    }
    ytd_facts = xbrl_new_method.filter_us_gaap_facts(_companyfacts(ytd_tags))
    ytd_rec = xbrl_new_method.build_period_record(ytd_facts, "us_equity:YTDNCI", "2027-03-31")
    assert ytd_rec is None or ytd_rec.roe is None

    late_eq_tags = _el_base_tags()
    late_eq_tags[_SE] = [
        _entry(3_890e6, "2025-09-30", "2025-10-30"),
        _entry(3_806e6, "2026-06-30", "2026-11-15"),
        _entry(4_038e6, "2026-09-30", "2026-11-15"),
    ]
    late_eq_tags[_MI] = [_entry(25e6, "2026-06-30", "2026-11-15")]
    late_facts = xbrl_new_method.filter_us_gaap_facts(_companyfacts(late_eq_tags))
    late_rec = xbrl_new_method.build_period_record(late_facts, "us_equity:LATEEQ", "2026-09-30")
    assert late_rec is None or late_rec.roe is None

    unverified_tags: dict[str, list[SecFactEntry]] = {
        _PL: [_entry(1_000e6, "2026-06-30", "2026-08-19", start="2025-07-01", form="10-K")],
        _NI: [
            _entry(100e6, "2025-09-30", "2025-10-30", start="2025-07-01"),
            _entry(100e6, "2025-09-30", "2026-11-02", start="2025-07-01"),
            _entry(125e6, "2026-09-30", "2026-11-02", start="2026-07-01"),
        ],
        _SE_NCI: [_entry(10_000e6, "2026-06-30", "2026-08-19", form="10-K")],
        _SE: [_entry(5_000e6, "2026-09-30", "2026-11-02")],
    }
    unverified_facts = xbrl_new_method.filter_us_gaap_facts(_companyfacts(unverified_tags))
    unverified_rec = xbrl_new_method.build_period_record(
        unverified_facts, "us_equity:UNVER", "2026-09-30"
    )
    assert unverified_rec is None or unverified_rec.roe is None


def test_bridge_cannot_bypass_same_tag_restated_year_refusal() -> None:
    tags: dict[str, list[SecFactEntry]] = {
        _NI: [
            _entry(182e6, "2026-06-30", "2026-08-19", start="2025-07-01", form="10-K"),
            _entry(45e6, "2026-03-31", "2026-08-19", start="2026-01-01", form="10-K"),
            _entry(45e6, "2026-06-30", "2026-08-19", start="2026-04-01", form="10-K"),
            _entry(40e6, "2025-12-31", "2027-02-02", start="2025-07-01"),
            _entry(233e6, "2026-12-31", "2027-02-02", start="2026-07-01"),
        ],
        _PL: [
            _entry(182e6, "2026-06-30", "2026-08-19", start="2025-07-01", form="10-K"),
        ],
        _SE: [
            _entry(3_806e6, "2026-06-30", "2026-08-19", form="10-K"),
            _entry(4_038e6, "2026-12-31", "2027-02-02"),
        ],
    }
    facts = xbrl_new_method.filter_us_gaap_facts(_companyfacts(tags))
    values, pit_refusals = xbrl_new_method._period_values_with_refusals(
        facts, "us_equity:BYPASS", "2026-12-31"
    )
    assert "roe" not in values
    assert pit_refusals["roe"][0] == date(2027, 2, 2)


def test_small_profit_loss_vs_net_income_gap_never_mixes_bases() -> None:
    # ProfitLoss ($182M) differs from NetIncomeLoss ($180M) by 1.1% (< 2% tolerance).
    # Same-tag NetIncomeLoss ($180M) must be used; consolidated ProfitLoss must never mix in.
    tags = _el_base_tags()
    tags[_NI] = [
        *tags[_NI],
        _entry(180e6, "2026-06-30", "2026-08-19", start="2025-07-01", form="10-K"),
    ]
    facts = xbrl_new_method.filter_us_gaap_facts(_companyfacts(tags))
    rec = xbrl_new_method.build_period_record(facts, "us_equity:NCI1PCT", "2026-09-30")
    assert rec is not None
    assert rec.roe == pytest.approx((233e6 + 180e6 - 47e6) / 4_038e6)

    # Without FY NetIncomeLoss, a 1.1% gap on Q1 FY26 comparative must still block the bridge.
    comp_gap_tags = _el_base_tags()
    comp_gap_tags[_PL] = [
        *comp_gap_tags[_PL],
        _entry(48e6, "2025-09-30", "2025-10-30", start="2025-07-01"),
    ]
    comp_facts = xbrl_new_method.filter_us_gaap_facts(_companyfacts(comp_gap_tags))
    comp_rec = xbrl_new_method.build_period_record(comp_facts, "us_equity:NCIGAP", "2026-09-30")
    assert comp_rec is None or comp_rec.roe is None


def test_income_tag_bridge_preserves_pit_invariance_and_restatement_refusal() -> None:
    pit_tags = _el_base_tags()
    pit_tags[_MI] = [_entry(200e6, "2026-06-30", "2027-08-19", form="10-K")]
    pit_tags[_NI] = [
        *pit_tags[_NI],
        _entry(182e6, "2026-06-30", "2027-08-19", start="2025-07-01", form="10-K"),
    ]
    pit_facts = xbrl_new_method.filter_us_gaap_facts(_companyfacts(pit_tags))
    pit_rec = xbrl_new_method.build_period_record(pit_facts, "us_equity:ELPIT", "2026-09-30")
    assert pit_rec is not None
    assert pit_rec.filing_date == date(2026, 11, 2)
    assert pit_rec.roe == pytest.approx((233e6 + 182e6 - 47e6) / 4_038e6)

    restated_tags = _el_base_tags()
    restated_tags[_NI] = [
        _entry(47e6, "2025-09-30", "2025-10-30", start="2025-07-01"),
        _entry(20e6, "2025-09-30", "2026-11-02", start="2025-07-01"),
        _entry(233e6, "2026-09-30", "2026-11-02", start="2026-07-01"),
    ]
    restated_facts = xbrl_new_method.filter_us_gaap_facts(_companyfacts(restated_tags))
    values, pit_refusals = xbrl_new_method._period_values_with_refusals(
        restated_facts, "us_equity:ELREST", "2026-09-30"
    )
    assert "roe" not in values
    assert pit_refusals["roe"][0] == date(2026, 11, 2)
