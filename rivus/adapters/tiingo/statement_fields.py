"""Optional Tiingo statement fields (balance sheet / income / cash flow).

UNVERIFIED dataCodes (from vendor documentation, not a captured response): after
the first BACKFILL a code that never appears gets an ``UNAVAILABLE`` availability
row per instrument, no check mark, ``fetch_field_id`` = the code. A code absent from
one statement yields no observation, never a default. Cash-flow values may be
year-to-date (unverified). Values are raw statement figures.
"""

from __future__ import annotations

from dataclasses import dataclass

from rivus.adapters.tiingo.types import TiingoStatementSection
from rivus.core.market_data.fields.ingestion.types import PointInTimeBasis


@dataclass(frozen=True)
class TiingoStatementField:
    """One raw statement value ingested QUARTERLY / FFILL, stamped at ``filing_date``.

    ``data_code`` is looked up inside ``section`` only (the flattened map used for
    the required fields would let a same-named code in a later section win). An
    absent or null code yields no observation for that statement.
    """

    field_name: str
    section: TiingoStatementSection
    data_code: str
    description: str
    basis: PointInTimeBasis


_BS = TiingoStatementSection.BALANCE_SHEET
_IS = TiingoStatementSection.INCOME_STATEMENT
_CF = TiingoStatementSection.CASH_FLOW


def _spec(name: str, section: TiingoStatementSection, code: str, text: str) -> TiingoStatementField:
    return TiingoStatementField(
        field_name=f"tiingo_{name}",
        section=section,
        data_code=code,
        description=(
            f"{text}, quarterly, as reported by Tiingo. Stamped at the filing date. Whether "
            "values are as first filed or later restated is not confirmed."
        ),
        basis=PointInTimeBasis.FILING_DATE_STAMPED_BASIS_UNVERIFIED,
    )


TIINGO_STATEMENT_FIELDS: tuple[TiingoStatementField, ...] = (
    _spec("total_assets", _BS, "totalAssets", "Total assets"),
    _spec("total_liabilities", _BS, "totalLiabilities", "Total liabilities"),
    _spec("equity", _BS, "equity", "Shareholders' equity"),
    _spec("debt", _BS, "debt", "Total debt"),
    _spec("cash_and_equivalents", _BS, "cashAndEq", "Cash and equivalents"),
    _spec("assets_current", _BS, "assetsCurrent", "Current assets"),
    _spec("liabilities_current", _BS, "liabilitiesCurrent", "Current liabilities"),
    _spec("revenue", _IS, "revenue", "Revenue"),
    _spec("gross_profit", _IS, "grossProfit", "Gross profit"),
    _spec("operating_income", _IS, "opinc", "Operating income"),
    _spec("net_income", _IS, "netinc", "Net income"),
    _spec("ebit", _IS, "ebit", "EBIT"),
    _spec("ebitda", _IS, "ebitda", "EBITDA"),
    _spec("capex", _CF, "capex", "Capital expenditure"),
    _spec("depreciation_amortization", _CF, "depamor", "Depreciation and amortization"),
)


def validate_statement_fields(specs: tuple[TiingoStatementField, ...]) -> None:
    """Reject duplicate field names or duplicate ``(section, dataCode)`` pairs.

    A repeated dataCode in one section would yield two observations with the same
    filing timestamp for one field and raise mid-ingestion.
    """
    names = [spec.field_name for spec in specs]
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate statement field names: {sorted(names)}")
    pairs = [(spec.section, spec.data_code) for spec in specs]
    duplicates = sorted({pair for pair in pairs if pairs.count(pair) > 1})
    if duplicates:
        raise ValueError(f"duplicate (section, dataCode) pairs: {duplicates}")
