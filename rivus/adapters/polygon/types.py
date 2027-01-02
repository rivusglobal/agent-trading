"""Small value types and enums of ``rivus.adapters.polygon``."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date


@dataclass(frozen=True)
class PolygonFundamentalRecord:
    """One instrument's derived per-share fundamentals for one fiscal quarter.

    ``fiscal_period_end`` is the fiscal-period end (effective/fiscal time — must
    NOT be used to stamp observations). ``filing_date`` is the availability time
    used for stamping.
    """

    instrument_id: str
    fiscal_period_end: date
    filing_date: date
    roe: float | None
    book_value_ps: float | None
    cfo_ps: float | None
    sales_ps: float | None
    div_ttm_ps: float | None
