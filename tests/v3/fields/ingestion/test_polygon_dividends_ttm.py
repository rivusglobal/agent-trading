"""Unit tests for Polygon ``div_ttm_ps`` exit records and per-payment split restatement."""

from __future__ import annotations

import logging
from datetime import date, timedelta
from decimal import Decimal
from typing import cast

import pytest
import requests

from rivus.adapters.polygon.financials_client import (
    HttpPolygonFinancialsClient,
    _derive_dividend_only_records,
    _ttm_dividend_ps,
)
from rivus.adapters.polygon.reference_client import to_decimal
from rivus.core.market_data.fields.ingestion.errors import HttpStatusError


class _JsonResponse:
    def __init__(self, status_code: int, payload: object) -> None:
        self.status_code = status_code
        self._payload = payload
        self.text = str(payload)
        self.headers: dict[str, str] = {}

    def json(self) -> object:
        return self._payload


def test_364_day_spaced_quarterly_payments_emit_exit_records_summing_four_payments() -> None:
    # Quarterly ex-dates spaced 364 days year-over-year (same weekday each year).
    payments = [
        (date(2023, 3, 3), Decimal("1.00")),
        (date(2023, 6, 2), Decimal("1.00")),
        (date(2023, 9, 1), Decimal("1.00")),
        (date(2023, 12, 1), Decimal("1.00")),
        (date(2024, 3, 1), Decimal("1.00")),  # 364 days after 2023-03-03 (2024 is leap year)
        (date(2024, 5, 31), Decimal("1.00")),  # 364 days after 2023-06-02
    ]
    records = _derive_dividend_only_records(
        "us_equity:PAY",
        payments,
        start=date(2023, 1, 1),
        end=date(2024, 12, 31),
    )
    by_day = {r.filing_date: r.div_ttm_ps for r in records}

    # On 2024-03-01 five payments fall inside (2023-03-02, 2024-03-01], then on 2024-03-02
    # (2023-03-03 + 365d) an exit record drops the year-ago payment so the quarter reads 4.00.
    assert by_day[date(2023, 12, 1)] == pytest.approx(4.0)
    assert by_day[date(2024, 3, 1)] == pytest.approx(5.0)
    assert date(2024, 3, 2) in by_day
    assert by_day[date(2024, 3, 2)] == pytest.approx(4.0)

    # Same for the next quarter: 2023-06-02 + 365d == 2024-06-01 reverts to 4.00.
    assert by_day[date(2024, 5, 31)] == pytest.approx(5.0)
    assert date(2024, 6, 1) in by_day
    assert by_day[date(2024, 6, 1)] == pytest.approx(4.0)

    # Forward-filling across the entire Q1 2024 interval [2024-03-02 .. 2024-05-30] sums 4 payments.
    sorted_days = sorted(by_day)
    day = date(2024, 3, 2)
    while day < date(2024, 5, 31):
        active = max(d for d in sorted_days if d <= day)
        assert by_day[active] == pytest.approx(4.0)
        day += timedelta(days=1)


def test_stopped_dividend_payer_falls_to_zero_at_last_ex_date_plus_365_days() -> None:
    payments = [
        (date(2022, 3, 1), Decimal("0.50")),
        (date(2022, 6, 1), Decimal("0.50")),
        (date(2022, 9, 1), Decimal("0.50")),
        (date(2022, 12, 1), Decimal("0.50")),
    ]
    records = _derive_dividend_only_records(
        "us_equity:STOP",
        payments,
        start=date(2022, 1, 1),
        end=date(2024, 1, 1),
    )
    by_day = {r.filing_date: r.div_ttm_ps for r in records}

    assert by_day[date(2022, 12, 1)] == pytest.approx(2.00)
    assert by_day[date(2023, 3, 1)] == pytest.approx(1.50)
    assert by_day[date(2023, 6, 1)] == pytest.approx(1.00)
    assert by_day[date(2023, 9, 1)] == pytest.approx(0.50)
    assert by_day[date(2023, 12, 1)] == pytest.approx(0.00)

    # A window starting after the last payment still emits its exit record inside [start, end].
    windowed = _derive_dividend_only_records(
        "us_equity:STOP",
        payments,
        start=date(2023, 11, 1),
        end=date(2023, 12, 31),
    )
    assert [(r.filing_date, r.div_ttm_ps) for r in windowed] == [(date(2023, 12, 1), 0.0)]


def test_per_payment_split_factors_applied_before_summing_across_mid_year_splits() -> None:
    # 10-for-1 split on 2024-06-10: three pre-split $0.04 payments + one post-split $0.01 payment.
    payments = [
        (date(2023, 9, 6), Decimal("0.04")),
        (date(2023, 12, 5), Decimal("0.04")),
        (date(2024, 3, 5), Decimal("0.04")),
        (date(2024, 6, 11), Decimal("0.01")),
        (date(2024, 9, 12), Decimal("0.01")),
    ]
    splits = [(date(2024, 6, 10), Decimal("10"))]

    # Before the split, pre-split payments stay on pre-split basis (no lookahead).
    assert _ttm_dividend_ps(payments, date(2024, 3, 5), splits) == Decimal("0.12")
    # On/after the split, each pre-split payment is divided by 10 before summing with $0.01.
    assert _ttm_dividend_ps(payments, date(2024, 6, 11), splits) == Decimal("0.022")
    # On 2024-09-05 (2023-09-06 + 365d, 2024 is leap year), 2023-09-06 exits -> 2*0.004 + 0.01.
    assert _ttm_dividend_ps(payments, date(2024, 9, 5), splits) == Decimal("0.018")
    # On 2024-09-12: 2*0.004 + 2*0.01 = 0.028.
    assert _ttm_dividend_ps(payments, date(2024, 9, 12), splits) == Decimal("0.028")

    # Payment on the split execution date itself is already post-split (not double-divided).
    same_day_payments = [
        (date(2024, 3, 5), Decimal("0.04")),
        (date(2024, 6, 10), Decimal("0.01")),
    ]
    assert _ttm_dividend_ps(same_day_payments, date(2024, 6, 10), splits) == Decimal("0.014")

    # Reverse split (1-for-10, ratio=0.1) multiplies pre-split per-share payments by 10.
    reverse_splits = [(date(2024, 6, 10), Decimal("0.1"))]
    assert _ttm_dividend_ps(same_day_payments, date(2024, 6, 10), reverse_splits) == Decimal("0.41")


def test_http_polygon_client_fetches_splits_and_applies_before_summing_in_both_modes() -> None:
    dividends_payload = {
        "results": [
            {"ex_dividend_date": "2023-09-06", "cash_amount": 0.04},
            {"ex_dividend_date": "2023-12-05", "cash_amount": 0.04},
            {"ex_dividend_date": "2024-03-05", "cash_amount": 0.04},
            {"ex_dividend_date": "2024-06-11", "cash_amount": 0.01},
        ]
    }
    splits_payload = {
        "results": [
            {"execution_date": "2024-06-10", "split_from": 1, "split_to": 10},
        ]
    }

    class _Session403Statements:
        def get(self, url: str, *, params: dict[str, str], timeout: float) -> _JsonResponse:
            del params, timeout
            if "dividends" in url:
                return _JsonResponse(200, dividends_payload)
            if "splits" in url:
                return _JsonResponse(200, splits_payload)
            return _JsonResponse(403, {"status": "NOT_AUTHORIZED"})

    client = HttpPolygonFinancialsClient(
        api_key="test-key",
        session=cast(requests.Session, _Session403Statements()),
        sleep=lambda _s: None,
    )
    records = client.fetch_fundamentals("us_equity:NVDA", date(2024, 1, 1), date(2024, 12, 31))
    by_day = {r.filing_date: r.div_ttm_ps for r in records}
    assert by_day[date(2024, 3, 5)] == pytest.approx(0.12)
    assert by_day[date(2024, 6, 11)] == pytest.approx(0.022)
    assert by_day[date(2024, 9, 5)] == pytest.approx(0.018)
    assert by_day[date(2024, 12, 4)] == pytest.approx(0.014)

    class _SessionBadSplit:
        def get(self, url: str, *, params: dict[str, str], timeout: float) -> _JsonResponse:
            del params, timeout
            if "dividends" in url:
                return _JsonResponse(200, dividends_payload)
            if "splits" in url:
                return _JsonResponse(
                    200,
                    {
                        "results": [
                            {"execution_date": "2024-06-10", "split_from": 0, "split_to": 10}
                        ]
                    },
                )
            return _JsonResponse(403, {"status": "NOT_AUTHORIZED"})

    bad_client = HttpPolygonFinancialsClient(
        api_key="test-key",
        session=cast(requests.Session, _SessionBadSplit()),
        sleep=lambda _s: None,
    )
    with pytest.raises(ValueError, match="invalid ratio"):
        bad_client.fetch_fundamentals("us_equity:NVDA", date(2024, 1, 1), date(2024, 12, 31))


@pytest.mark.parametrize(
    ("split_from", "split_to"),
    [
        (1, float("inf")),
        (float("inf"), 10),
        (1, float("nan")),
        (float("nan"), 10),
        (1, float("-inf")),
    ],
)
def test_non_finite_split_values_are_rejected_loudly(split_from: float, split_to: float) -> None:
    assert to_decimal(float("inf")) is None
    assert to_decimal(float("-inf")) is None
    assert to_decimal(float("nan")) is None

    class _SessionNonFiniteSplit:
        def get(self, url: str, *, params: dict[str, str], timeout: float) -> _JsonResponse:
            del params, timeout
            if "dividends" in url:
                return _JsonResponse(
                    200,
                    {"results": [{"ex_dividend_date": "2024-03-05", "cash_amount": 0.04}]},
                )
            if "splits" in url:
                return _JsonResponse(
                    200,
                    {
                        "results": [
                            {
                                "execution_date": "2024-06-10",
                                "split_from": split_from,
                                "split_to": split_to,
                            }
                        ]
                    },
                )
            return _JsonResponse(403, {"status": "NOT_AUTHORIZED"})

    client = HttpPolygonFinancialsClient(
        api_key="test-key",
        session=cast(requests.Session, _SessionNonFiniteSplit()),
        sleep=lambda _s: None,
    )
    with pytest.raises(ValueError, match="invalid ratio"):
        client.fetch_fundamentals("us_equity:NVDA", date(2024, 1, 1), date(2024, 12, 31))


@pytest.mark.parametrize(
    "bad_next_url",
    [
        "https://evil.example/v3/reference/dividends?cursor=secret-cursor",
        "http://api.polygon.io/v3/reference/dividends?cursor=secret-cursor",
        "https://user:pass@api.polygon.io/v3/reference/dividends?cursor=secret-cursor",
        "https://api.polygon.io:8443/v3/reference/dividends?cursor=secret-cursor",
    ],
)
def test_fetch_all_pages_rejects_untrusted_next_url_before_forwarding_api_key(
    bad_next_url: str,
) -> None:
    seen_urls: list[str] = []

    class _SessionRedirect:
        def get(self, url: str, *, params: dict[str, str], timeout: float) -> _JsonResponse:
            del params, timeout
            seen_urls.append(url)
            return _JsonResponse(200, {"results": [], "next_url": bad_next_url})

    client = HttpPolygonFinancialsClient(
        api_key="secretPolygonKey12345",
        session=cast(requests.Session, _SessionRedirect()),
        sleep=lambda _s: None,
    )
    with pytest.raises(ValueError, match="untrusted next_url") as exc_info:
        client._fetch_all_pages("https://api.polygon.io/v3/reference/dividends", {"apiKey": "k"})

    assert len(seen_urls) == 1
    assert "secret-cursor" not in str(exc_info.value)
    assert "secretPolygonKey12345" not in str(exc_info.value)


def test_fetch_all_pages_accepts_allowed_polygon_and_massive_hosts() -> None:
    replies = [
        _JsonResponse(
            200,
            {
                "results": [{"ex_dividend_date": "2024-03-05", "cash_amount": 0.04}],
                "next_url": "https://api.massive.com/v3/reference/dividends?cursor=page2",
            },
        ),
        _JsonResponse(
            200,
            {"results": [{"ex_dividend_date": "2024-06-11", "cash_amount": 0.01}]},
        ),
    ]

    class _SessionAllowed:
        def get(self, _url: str, *, params: dict[str, str], timeout: float) -> _JsonResponse:
            del params, timeout
            return replies.pop(0)

    client = HttpPolygonFinancialsClient(
        api_key="test-key",
        session=cast(requests.Session, _SessionAllowed()),
        sleep=lambda _s: None,
    )
    rows = client._fetch_all_pages("https://api.polygon.io/v3/reference/dividends", {"apiKey": "k"})
    assert len(rows) == 2


def _statement_payloads(
    filing_date: str = "2024-07-01", period_end: str = "2024-06-30"
) -> tuple[dict[str, object], dict[str, object], dict[str, object]]:
    income: dict[str, object] = {
        "results": [
            {
                "filing_date": filing_date,
                "period_end": period_end,
                "consolidated_net_income_loss": 200.0,
                "revenue": 1000.0,
                "basic_shares_outstanding": 100.0,
            }
        ]
    }
    balance: dict[str, object] = {
        "results": [
            {
                "filing_date": filing_date,
                "period_end": period_end,
                "total_equity_attributable_to_parent": 1000.0,
            }
        ]
    }
    cash_flow: dict[str, object] = {
        "results": [
            {
                "filing_date": filing_date,
                "period_end": period_end,
                "net_cash_from_operating_activities": 300.0,
            }
        ]
    }
    return income, balance, cash_flow


@pytest.mark.parametrize(
    "dividends",
    [
        [
            {"ex_dividend_date": "2023-09-06", "cash_amount": 1.00},
            {"ex_dividend_date": "2023-12-05", "cash_amount": 1.00},
            {"ex_dividend_date": "2024-03-05", "cash_amount": 1.00},
            {"ex_dividend_date": "2024-06-11", "cash_amount": 1.00},
        ],
        [
            {"ex_dividend_date": "2023-09-06", "cash_amount": 0.04},
            {"ex_dividend_date": "2023-12-05", "cash_amount": 0.04},
            {"ex_dividend_date": "2024-03-05", "cash_amount": 0.04},
            {"ex_dividend_date": "2024-06-11", "cash_amount": 0.01},
        ],
    ],
    ids=["no_split", "mid_year_10_for_1_split"],
)
def test_splits_403_suppresses_div_ttm_ps_keeps_statements_and_caches(
    dividends: list[dict[str, object]], caplog: pytest.LogCaptureFixture
) -> None:
    income, balance, cash_flow = _statement_payloads()
    split_calls = 0

    class _SessionSplits403:
        def get(self, url: str, *, params: dict[str, str], timeout: float) -> _JsonResponse:
            nonlocal split_calls
            del params, timeout
            if "dividends" in url:
                return _JsonResponse(200, {"results": dividends})
            if "splits" in url:
                split_calls += 1
                return _JsonResponse(403, {"status": "NOT_AUTHORIZED"})
            if "income-statements" in url:
                return _JsonResponse(200, income)
            if "balance-sheets" in url:
                return _JsonResponse(200, balance)
            if "cash-flow-statements" in url:
                return _JsonResponse(200, cash_flow)
            raise AssertionError(f"unexpected url: {url}")

    client = HttpPolygonFinancialsClient(
        api_key="test-key",
        session=cast(requests.Session, _SessionSplits403()),
        sleep=lambda _s: None,
    )
    with caplog.at_level(logging.WARNING):
        first = client.fetch_fundamentals("us_equity:AAPL", date(2024, 1, 1), date(2024, 12, 31))
        second = client.fetch_fundamentals("us_equity:MSFT", date(2024, 1, 1), date(2024, 12, 31))

    assert client.splits_entitled is False
    assert client.statements_entitled is True
    assert split_calls == 1
    warnings = [r for r in caplog.records if r.message == "polygon_financials_splits_not_entitled"]
    assert len(warnings) == 1
    for records in (first, second):
        assert len(records) == 1
        rec = records[0]
        assert rec.roe == pytest.approx(0.2)
        assert rec.book_value_ps == pytest.approx(10.0)
        assert rec.cfo_ps == pytest.approx(3.0)
        assert rec.sales_ps == pytest.approx(10.0)
        assert rec.div_ttm_ps is None


def test_splits_403_and_statements_403_returns_empty_without_crash() -> None:
    split_calls = 0

    class _SessionBoth403:
        def get(self, url: str, *, params: dict[str, str], timeout: float) -> _JsonResponse:
            nonlocal split_calls
            del params, timeout
            if "dividends" in url:
                return _JsonResponse(
                    200,
                    {"results": [{"ex_dividend_date": "2024-03-05", "cash_amount": 0.04}]},
                )
            if "splits" in url:
                split_calls += 1
            return _JsonResponse(403, {"status": "NOT_AUTHORIZED"})

    client = HttpPolygonFinancialsClient(
        api_key="test-key",
        session=cast(requests.Session, _SessionBoth403()),
        sleep=lambda _s: None,
    )
    assert client.fetch_fundamentals("us_equity:AAPL", date(2024, 1, 1), date(2024, 12, 31)) == []
    assert client.fetch_fundamentals("us_equity:MSFT", date(2024, 1, 1), date(2024, 12, 31)) == []
    assert client.splits_entitled is False
    assert client.statements_entitled is False
    assert split_calls == 1


@pytest.mark.parametrize("status_code", [401, 500])
def test_splits_non_403_http_error_still_raises(status_code: int) -> None:
    class _SessionSplitsError:
        def get(self, url: str, *, params: dict[str, str], timeout: float) -> _JsonResponse:
            del params, timeout
            if "dividends" in url:
                return _JsonResponse(
                    200,
                    {"results": [{"ex_dividend_date": "2024-03-05", "cash_amount": 0.04}]},
                )
            if "splits" in url:
                return _JsonResponse(status_code, {"status": "ERROR"})
            raise AssertionError(f"unexpected url: {url}")

    client = HttpPolygonFinancialsClient(
        api_key="test-key",
        session=cast(requests.Session, _SessionSplitsError()),
        sleep=lambda _s: None,
    )
    with pytest.raises(HttpStatusError) as exc_info:
        client.fetch_fundamentals("us_equity:AAPL", date(2024, 1, 1), date(2024, 12, 31))
    assert exc_info.value.http_status == status_code
    assert client.splits_entitled is None


def test_empty_dividends_skips_splits_request_and_emits_zero_dividend() -> None:
    income, balance, cash_flow = _statement_payloads()
    split_calls = 0

    class _SessionNoDividends:
        def get(self, url: str, *, params: dict[str, str], timeout: float) -> _JsonResponse:
            nonlocal split_calls
            del params, timeout
            if "dividends" in url:
                return _JsonResponse(200, {"results": []})
            if "splits" in url:
                split_calls += 1
                raise AssertionError("splits endpoint must not be queried without dividends")
            if "income-statements" in url:
                return _JsonResponse(200, income)
            if "balance-sheets" in url:
                return _JsonResponse(200, balance)
            if "cash-flow-statements" in url:
                return _JsonResponse(200, cash_flow)
            raise AssertionError(f"unexpected url: {url}")

    client = HttpPolygonFinancialsClient(
        api_key="test-key",
        session=cast(requests.Session, _SessionNoDividends()),
        sleep=lambda _s: None,
    )
    records = client.fetch_fundamentals("us_equity:NODV", date(2024, 1, 1), date(2024, 12, 31))
    assert split_calls == 0
    assert client.splits_entitled is None
    assert len(records) == 1
    assert records[0].div_ttm_ps == pytest.approx(0.0)
