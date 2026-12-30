"""Tiingo vendor client protocol + the real credential-gated HTTP client.

The Tiingo fundamentals job depends only on the :class:`TiingoClient` protocol.
A synthetic fixture client satisfies it in tests; :class:`HttpTiingoClient` is
the real HTTP implementation used in production. It is credential-gated: the
constructor raises :class:`CredentialsNotConfiguredError` when the Tiingo key
env var (``TIINGO_KEY``) is absent.

The protocol's point-in-time guarantee rests on one confirmed fact: each statement carries a
real, distinct filing/availability date (``filing_date``, the statement's ``date`` field —
"the date the statement data was released to the public", confirmed from Tiingo's public
docs) separate from the fiscal-period-end date (``fiscal_period_end``). The job stamps
observations with ``filing_date``, never ``fiscal_period_end``. The response carries no
calendar-date dataCode for the fiscal period end, only integer ``quarter``/``year``, so
``fiscal_period_end`` is derived as the calendar quarter-end date.

``asReported=true`` is sent as a request parameter per the vendor's data-
methodology FAQ, but Tiingo's public `/statements` docs do not document it as
an accepted query parameter of this endpoint, so whether it actually changes
prior-period *values* to original-as-filed figures (vs. Tiingo's default,
which may return since-restated values for prior periods) is unconfirmed.
This does not affect the filing-date guarantee above, only whether a given
statement's numeric values are the original-as-filed figures or later
restatements — see the caveat on each field's description in
``tiingo_job.py``.
"""

from __future__ import annotations

import logging
import os
from datetime import date, timedelta
from http import HTTPStatus
from typing import Any, Protocol, runtime_checkable

import requests

from rivus.adapters.local.http import (
    HTTP_TIMEOUT_SECONDS,
    require_http_success,
    symbol_from_instrument_id,
    vendor_key,
)
from rivus.adapters.tiingo.constant import TIINGO_PLAN_TICKER_LIMIT_MARKER, TIINGO_TOKEN_ENV
from rivus.adapters.tiingo.statement_fields import TIINGO_STATEMENT_FIELDS
from rivus.adapters.tiingo.symbol_url import symbol_url
from rivus.adapters.tiingo.types import (
    TiingoFundamentalRecord,
    TiingoStatementRecord,
    TiingoStatementSection,
)
from rivus.core.market_data.fields.ingestion.constant import (
    CLIENT_TIINGO,
    CLIENT_TIINGO_STATEMENTS,
)
from rivus.core.market_data.fields.ingestion.errors import (
    CredentialsNotConfiguredError,
    SourceCannotServeInstrumentError,
)

logger = logging.getLogger(__name__)

# Tiingo fundamentals statements endpoint (confirmed against the live docs at
# https://www.tiingo.com/documentation/fundamentals): a GET returning a list of
# statement objects, each carrying ``date`` (public-release/filing date),
# ``quarter``/``year``, and ``statementData`` nested by
# overview/balanceSheet/incomeStatement/cashFlow — each an array of
# ``{dataCode, value}`` pairs.
TIINGO_FUNDAMENTALS_PROVIDER_NAME = "tiingo_fundamentals"
TIINGO_STATEMENTS_URL_TEMPLATE = "https://api.tiingo.com/tiingo/fundamentals/{symbol}/statements"

# Top-level statement-object keys.
_FILING_DATE_KEY = "date"
_QUARTER_KEY = "quarter"
_YEAR_KEY = "year"
_STATEMENT_DATA_KEY = "statementData"
# Nested statementData sections that hold ``{dataCode, value}`` arrays.
_STATEMENT_SECTIONS: tuple[str, ...] = tuple(section.value for section in TiingoStatementSection)

_DATA_CODE_ROE = "roe"
_DATA_CODE_BVPS = "bvps"
_DATA_CODE_RPS = "rps"
_DATA_CODE_NCFO = "ncfo"
_DATA_CODE_PAY_DIV = "payDiv"
_DATA_CODE_SHARES_BASIC = "sharesBasic"

# Calendar quarter-end month/day for deterministic fiscal_period_end derivation
# from the statement's integer ``quarter``/``year`` fields. No calendar-date
# dataCode exists in the real response for fiscal period end (only filing
# ``date``, plus integer ``quarter``/``year``) — see addendum.
_QUARTER_END_MONTH_DAY: dict[int, tuple[int, int]] = {
    1: (3, 31),
    2: (6, 30),
    3: (9, 30),
    4: (12, 31),
}

# Trailing-twelve-month dividend window: current statement plus its 3
# immediately preceding fiscal quarters.
_TTM_QUARTER_COUNT = 4
# Tiingo returns an ADDITIONAL annual/FY statement alongside each Q4 quarterly
# statement, sharing the same filing ``date`` but with ``quarter == 0``. This
# annual statement lacks the per-share overview dataCodes (``roe``/``bvps``/
# ``rps``) entirely (confirmed against a live AAPL response)
# and is not a real fiscal quarter, so it must be excluded
# before fiscal-order sorting/TTM windowing rather than raising on its
# missing dataCodes.
_ANNUAL_STATEMENT_QUARTER = 0
# Internal vendor fetch is padded earlier than the requested ``start`` so that the
# latest statement filed BEFORE ``start`` (carried in, see ``fetch_fundamentals``)
# still has a complete trailing-4-quarter history for div_ttm_ps. Derivation, worst
# case: the next statement after that carried-in statement S is filed on/after
# ``start``, so period_end(S) >= start - one quarter - max filing lag; the oldest
# statement S needs is 3 quarters before S and is filed on/after its period end.
# Padding = (3 + 1) quarters + max filing lag.
_MAX_QUARTER_DAYS = 92
_MAX_FILING_LAG_DAYS = 90  # 10-K deadline for a non-accelerated filer
_TTM_LOOKBACK_PADDING_DAYS = _TTM_QUARTER_COUNT * _MAX_QUARTER_DAYS + _MAX_FILING_LAG_DAYS
# Raw quarterly statements need no trailing-4-quarter TTM window; pad only far
# enough before ``start`` to carry in the latest statement filed before ``start``.
_STATEMENT_CARRY_IN_PADDING_DAYS = _MAX_QUARTER_DAYS + _MAX_FILING_LAG_DAYS


@runtime_checkable
class TiingoClient(Protocol):
    """Fetches Tiingo as-reported quarterly fundamentals for an instrument."""

    def fetch_fundamentals(
        self, instrument_id: str, start: date, end: date
    ) -> list[TiingoFundamentalRecord]:
        """Return quarterly records with ``filing_date`` in ``[start, end]``, plus carry-in.

        Each record's ``filing_date`` is the statement's real public-release
        date (confirmed distinct from ``fiscal_period_end``). Records are
        oldest-first by ``filing_date``. An empty list means no filings in
        range — surfaced loudly by the caller, never silently substituted.
        """
        ...


@runtime_checkable
class TiingoStatementsClient(Protocol):
    """Fetches raw Tiingo quarterly statement values for an instrument."""

    def fetch_statements(
        self, instrument_id: str, start: date, end: date
    ) -> list[TiingoStatementRecord]:
        """Return quarterly statement records with ``filing_date`` in ``[start, end]``, plus
        carry-in.

        Preserves every quarterly filing without requiring trailing-4-quarter TTM
        history or overview ratio dataCodes. Records are oldest-first by ``filing_date``.
        """
        ...


class HttpTiingoClient:
    """Credential-gated Tiingo HTTP client for as-reported quarterly fundamentals.

    The constructor raises :class:`CredentialsNotConfiguredError` without ``TIINGO_KEY`` or an
    explicit ``token``. ``filing_date`` is the statement's public-release ``date``, never derived
    from ``fiscal_period_end`` (``asReported`` caveat: module docstring).

    ``fetch_fundamentals`` requests ``_TTM_LOOKBACK_PADDING_DAYS`` before ``start`` so trailing
    4-quarter fields are complete, and returns records with ``start <= filing_date <= end`` plus
    the latest record filed before ``start`` (carry-in for forward fill; an incremental writer
    drops it if not newer than its series).
    """

    def __init__(self, token: str | None = None, session: requests.Session | None = None) -> None:
        resolved = token if token is not None else os.environ.get(TIINGO_TOKEN_ENV)
        if not resolved:
            raise CredentialsNotConfiguredError(vendor=CLIENT_TIINGO, env_var=TIINGO_TOKEN_ENV)
        self._token = vendor_key(resolved)
        self._session = session or requests.Session()

    def _fetch_raw_payload(
        self,
        instrument_id: str,
        vendor_fetch_start: date,
        end: date,
        *,
        client_name: str,
    ) -> list[dict[str, Any]]:
        symbol = symbol_from_instrument_id(instrument_id, TIINGO_FUNDAMENTALS_PROVIDER_NAME)
        url = symbol_url(TIINGO_STATEMENTS_URL_TEMPLATE, symbol)
        response = self._session.get(
            url,
            params={
                "startDate": vendor_fetch_start.isoformat(),
                "endDate": end.isoformat(),
                "asReported": "true",
            },
            headers={"Authorization": f"Token {self._token}"},
            timeout=HTTP_TIMEOUT_SECONDS,
        )
        # When the account's plan does not entitle fundamentals for a ticker,
        # Tiingo answers HTTP 400 naming the DOW 30. That
        # is a determined, per-instrument coverage fact, not a transient or
        # quota failure, so it is reported as cannot-serve and the run moves on
        # (failing here would abort every daily run). Any other
        # non-2xx still fails loud through require_http_success.
        if response.status_code == HTTPStatus.BAD_REQUEST and (
            TIINGO_PLAN_TICKER_LIMIT_MARKER in response.text
        ):
            raise SourceCannotServeInstrumentError(
                client=client_name,
                instrument_id=instrument_id,
                reason="Tiingo plan does not entitle fundamentals for this ticker",
            )
        require_http_success(TIINGO_FUNDAMENTALS_PROVIDER_NAME, response)
        payload: list[dict[str, Any]] = response.json()
        return payload

    def fetch_fundamentals(
        self, instrument_id: str, start: date, end: date
    ) -> list[TiingoFundamentalRecord]:
        # Fetch more history than [start, end] alone so real trailing-4-quarter
        # windows exist for div_ttm_ps near the start of the requested range
        # (AC15). The returned records are post-filtered back to [start, end].
        vendor_fetch_start = start - timedelta(days=_TTM_LOOKBACK_PADDING_DAYS)
        payload = self._fetch_raw_payload(
            instrument_id, vendor_fetch_start, end, client_name=CLIENT_TIINGO
        )
        all_parsed = [self._parse_statement(instrument_id, statement) for statement in payload]
        # Tiingo emits an extra annual/FY statement per fiscal year-end
        # (quarter == 0, same filing date as the Q4 quarterly statement) that
        # is not a real fiscal quarter and lacks the per-share overview
        # dataCodes — exclude it before any sorting/windowing.
        parsed = [p for p in all_parsed if p["quarter"] != _ANNUAL_STATEMENT_QUARTER]
        # Chronological fiscal order — (year, quarter) ascending, not
        # filing_date — since a late/amended filing could otherwise land out
        # of fiscal sequence (AC14).
        parsed.sort(key=lambda p: (p["year"], p["quarter"]))

        records: list[TiingoFundamentalRecord] = []
        for index, current in enumerate(parsed):
            trailing = parsed[max(0, index - (_TTM_QUARTER_COUNT - 1)) : index + 1]
            if len(trailing) < _TTM_QUARTER_COUNT:
                logger.info(
                    "tiingo_statement_excluded_insufficient_ttm_history",
                    extra={
                        "instrument_id": instrument_id,
                        "filing_date": current["filing_date"].isoformat(),
                        "fiscal_year": current["year"],
                        "fiscal_quarter": current["quarter"],
                        "trailing_quarters_available": len(trailing),
                        "trailing_quarters_required": _TTM_QUARTER_COUNT,
                    },
                )
                continue
            div_ttm_ps = _compute_ttm_dividend_ps(instrument_id, current, trailing)
            records.append(_build_record(instrument_id, current, div_ttm_ps))

        by_filing_date = sorted(records, key=lambda r: r.filing_date)
        carry_in = [r for r in by_filing_date if r.filing_date < start][-1:]
        in_range = [r for r in by_filing_date if start <= r.filing_date <= end]
        return carry_in + in_range

    def fetch_statements(
        self, instrument_id: str, start: date, end: date
    ) -> list[TiingoStatementRecord]:
        vendor_fetch_start = start - timedelta(days=_STATEMENT_CARRY_IN_PADDING_DAYS)
        payload = self._fetch_raw_payload(
            instrument_id, vendor_fetch_start, end, client_name=CLIENT_TIINGO_STATEMENTS
        )
        records: list[TiingoStatementRecord] = []
        for statement in payload:
            quarter = int(statement[_QUARTER_KEY])
            if quarter == _ANNUAL_STATEMENT_QUARTER:
                continue
            filing_date = date.fromisoformat(str(statement[_FILING_DATE_KEY])[:10])
            year = int(statement[_YEAR_KEY])
            records.append(
                TiingoStatementRecord(
                    instrument_id=instrument_id,
                    fiscal_period_end=_fiscal_period_end(quarter, year),
                    filing_date=filing_date,
                    statement_values=_statement_values(statement[_STATEMENT_DATA_KEY]),
                )
            )
        by_filing_date = sorted(records, key=lambda r: (r.filing_date, r.fiscal_period_end))
        carry_in = [r for r in by_filing_date if r.filing_date < start][-1:]
        in_range = [r for r in by_filing_date if start <= r.filing_date <= end]
        return carry_in + in_range

    def _parse_statement(self, instrument_id: str, statement: dict[str, Any]) -> dict[str, Any]:
        filing_date = date.fromisoformat(str(statement[_FILING_DATE_KEY])[:10])
        quarter = int(statement[_QUARTER_KEY])
        year = int(statement[_YEAR_KEY])
        data_codes = _flatten_data_codes(instrument_id, filing_date, statement)
        return {
            "filing_date": filing_date,
            "quarter": quarter,
            "year": year,
            "data_codes": data_codes,
            "statement_values": _statement_values(statement[_STATEMENT_DATA_KEY]),
        }


def _fiscal_period_end(quarter: int, year: int) -> date:
    """Deterministic calendar quarter-end date — never a vendor dataCode lookup."""
    if quarter not in _QUARTER_END_MONTH_DAY:
        raise ValueError(f"Tiingo statement has invalid quarter {quarter!r} for year {year}")
    month, day = _QUARTER_END_MONTH_DAY[quarter]
    return date(year, month, day)


def _compute_ttm_dividend_ps(
    instrument_id: str, current: dict[str, Any], trailing: list[dict[str, Any]]
) -> float:
    """Trailing-4-quarter sum(abs(payDiv)) / sharesBasic(current statement)."""
    total_div = 0.0
    for statement in trailing:
        pay_div = _require_data_code(
            instrument_id, statement["filing_date"], statement["data_codes"], _DATA_CODE_PAY_DIV
        )
        total_div += abs(float(pay_div))
    shares_basic = float(
        _require_data_code(
            instrument_id,
            current["filing_date"],
            current["data_codes"],
            _DATA_CODE_SHARES_BASIC,
        )
    )
    return total_div / shares_basic


def _build_record(
    instrument_id: str, current: dict[str, Any], div_ttm_ps: float
) -> TiingoFundamentalRecord:
    filing_date = current["filing_date"]
    data_codes = current["data_codes"]
    roe = float(_require_data_code(instrument_id, filing_date, data_codes, _DATA_CODE_ROE))
    bvps = float(_require_data_code(instrument_id, filing_date, data_codes, _DATA_CODE_BVPS))
    rps = float(_require_data_code(instrument_id, filing_date, data_codes, _DATA_CODE_RPS))
    ncfo = float(_require_data_code(instrument_id, filing_date, data_codes, _DATA_CODE_NCFO))
    shares_basic = float(
        _require_data_code(instrument_id, filing_date, data_codes, _DATA_CODE_SHARES_BASIC)
    )
    return TiingoFundamentalRecord(
        instrument_id=instrument_id,
        fiscal_period_end=_fiscal_period_end(current["quarter"], current["year"]),
        filing_date=filing_date,
        roe=roe,
        book_value_ps=bvps,
        cfo_ps=ncfo / shares_basic,
        sales_ps=rps,
        div_ttm_ps=div_ttm_ps,
        statement_values=current["statement_values"],
    )


def _statement_values(statement_data: dict[str, Any]) -> tuple[tuple[str, float], ...]:
    """Values of the optional statement fields present in their own section.

    An absent or null code is omitted, never substituted.
    """
    values: list[tuple[str, float]] = []
    for spec in TIINGO_STATEMENT_FIELDS:
        for entry in statement_data.get(spec.section.value, []):
            if entry["dataCode"] == spec.data_code and entry["value"] is not None:
                values.append((spec.field_name, float(entry["value"])))
    return tuple(values)


def _flatten_data_codes(
    instrument_id: str, filing_date: date, statement: dict[str, Any]
) -> dict[str, Any]:
    """Flatten a statement's nested ``{dataCode, value}`` arrays into one map."""
    statement_data = statement[_STATEMENT_DATA_KEY]
    flat: dict[str, Any] = {}
    for section in _STATEMENT_SECTIONS:
        for entry in statement_data.get(section, []):
            flat[entry["dataCode"]] = entry["value"]
    if not flat:
        raise ValueError(
            f"Tiingo statement for {instrument_id} filed {filing_date.isoformat()} carries no "
            f"dataCodes across sections {_STATEMENT_SECTIONS}"
        )
    return flat


def _require_data_code(
    instrument_id: str, filing_date: date, data_codes: dict[str, Any], data_code: str
) -> str | int | float:
    """Return a dataCode's value or raise loudly — absent or null is missing, never a default."""
    if data_codes.get(data_code) is None:
        raise KeyError(
            f"Tiingo statement for {instrument_id} filed {filing_date.isoformat()} is missing "
            f"required dataCode {data_code!r}; refusing to substitute a default"
        )
    return data_codes[data_code]
