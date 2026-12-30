"""Small value types and enums of ``rivus.adapters.tiingo``."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from enum import StrEnum


@dataclass(frozen=True)
class TiingoFundamentalRecord:
    """One instrument's quarterly fundamentals for one fiscal period.

    ``fiscal_period_end`` is the quarter-end (effective/fiscal time — must NOT be
    used to stamp observations). ``filing_date`` is the availability time used
    for stamping.
    """

    instrument_id: str
    fiscal_period_end: date
    filing_date: date
    roe: float
    book_value_ps: float
    cfo_ps: float
    sales_ps: float
    div_ttm_ps: float
    # (field_name, value) for the optional statement fields whose dataCode was
    # present; an absent code is omitted, never 0.
    statement_values: tuple[tuple[str, float], ...]


@dataclass(frozen=True)
class TiingoStatementRecord:
    """One instrument's raw quarterly statement values for one fiscal period.

    Decoupled from the trailing-4-quarter ``div_ttm_ps`` calculation and the
    overview ratio fields required by :class:`TiingoFundamentalRecord`, so
    quarterly statement filings are preserved even on short histories or when
    overview ratios are absent.
    """

    instrument_id: str
    fiscal_period_end: date
    filing_date: date
    statement_values: tuple[tuple[str, float], ...]


class TiingoStatementSection(StrEnum):
    """Values are Tiingo's own ``statementData`` keys."""

    OVERVIEW = "overview"
    BALANCE_SHEET = "balanceSheet"
    INCOME_STATEMENT = "incomeStatement"
    CASH_FLOW = "cashFlow"
