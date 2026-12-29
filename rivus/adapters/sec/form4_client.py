"""SEC Form 4 insider-transaction ``PeriodFetchSource`` client.

Shares the run's one throttled EDGAR client (``ClientKey.SEC_EDGAR``): a second
client would double the request rate against SEC's 10 req/s ceiling.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from xml.etree import ElementTree  # Element type hints only, never used to parse

import pyarrow as pa
from defusedxml import ElementTree as SafeElementTree  # parsing entry point (XXE-safe)

from rivus.adapters.sec.period_cache import is_period_final_or_fresh, stamp_fetched_at, utc_now
from rivus.adapters.sec.submission_filings import quarter_bounds, quarter_filings
from rivus.adapters.sec.xbrl_client import HttpSecXbrlClient, shared_sec_edgar_client
from rivus.core.market_data.bars.sources.period_fetch_source import (
    CachePeriod,
    PeriodFetchSource,
    PeriodGrain,
)
from rivus.core.market_data.fields.ingestion.constant import CLIENT_SEC_FORM4
from rivus.core.market_data.fields.ingestion.source_manifest import SharedClientPool

logger = logging.getLogger(__name__)

_ARCHIVES_URL_TEMPLATE = (
    "https://www.sec.gov/Archives/edgar/data/{cik}/{accession_nodashes}/{primary_document}"
)
# Exact form match only -- "4/A" amendments are excluded (an amendment is not
# a new transaction event; admitting one would double-count or inject a
# spurious late transaction, same rationale as sec_filings_job's 8-K/10-Q/10-K
# exclusion of amendments).
_FORM4 = "4"
# SEC's boolean schema type admits both spellings; the flags are optional and default to false.
_FLAG_VALUES: dict[str | None, bool] = {
    "1": True,
    "true": True,
    "0": False,
    "false": False,
    None: False,
}

_EMPTY_TABLE_SCHEMA = pa.schema(
    [
        ("symbol", pa.string()),
        ("accession_number", pa.string()),
        ("filing_date", pa.string()),
        ("accepted_at", pa.timestamp("us", tz="UTC")),
        ("transaction_date", pa.string()),
        ("transaction_code", pa.string()),
        ("shares", pa.float64()),
        ("price_per_share", pa.float64()),
        ("notional", pa.float64()),
        ("acquired_disposed_code", pa.string()),
        ("is_officer", pa.bool_()),
        ("is_director", pa.bool_()),
        ("is_ten_percent_owner", pa.bool_()),
        ("reporting_owner_cik", pa.string()),
    ]
)


def _element_text(parent: ElementTree.Element, tag: str) -> str | None:
    """Return ``parent/<tag>``'s text, or ``None`` if the tag is absent or blank."""
    child = parent.find(tag)
    if child is None or child.text is None:
        return None
    stripped = child.text.strip()
    return stripped or None


def _wrapped_value_text(parent: ElementTree.Element, tag: str) -> str | None:
    """Return ``parent/<tag>/value``'s text."""
    field = parent.find(tag)
    if field is None:
        return None
    return _element_text(field, "value")


def _parse_reporting_owner(root: ElementTree.Element) -> tuple[str, bool, bool, bool] | None:
    """Parse the first ``reportingOwner``'s CIK + relationship flags.

    Returns ``None`` when the filing carries no readable ``reportingOwner`` (a
    malformed filing) -- the caller must skip every transaction row rather than
    guess an owner.
    """
    owner = root.find("reportingOwner")
    if owner is None:
        return None
    cik = _element_text(owner, "reportingOwnerId/rptOwnerCik")
    relationship = owner.find("reportingOwnerRelationship")
    if cik is None or relationship is None:
        return None
    texts = [
        _element_text(relationship, tag) for tag in ("isOfficer", "isDirector", "isTenPercentOwner")
    ]
    if any(text not in _FLAG_VALUES for text in texts):
        return None
    is_officer, is_director, is_ten_percent_owner = (_FLAG_VALUES[text] for text in texts)
    return cik, is_officer, is_director, is_ten_percent_owner


def _parse_transaction_rows(
    root: ElementTree.Element,
    *,
    symbol: str,
    accession: str,
    filing_date_str: str,
    accepted_at: datetime,
) -> list[dict[str, object]]:
    """Parse every ``nonDerivativeTable/nonDerivativeTransaction`` into a row.

    A transaction missing any required field (date, code, shares, price, or
    acquired/disposed code -- e.g. a footnote-only row) is logged and excluded
    rather than zero-filled or guessed (fail-loud-no-silent-defaults).
    """
    owner = _parse_reporting_owner(root)
    if owner is None:
        logger.warning(
            "sec_form4_unreadable_reporting_owner",
            extra={"symbol": symbol, "accession_number": accession},
        )
        return []
    reporting_owner_cik, is_officer, is_director, is_ten_percent_owner = owner

    rows: list[dict[str, object]] = []
    for table in root.findall("nonDerivativeTable"):
        for transaction in table.findall("nonDerivativeTransaction"):
            transaction_date = _wrapped_value_text(transaction, "transactionDate")
            # Unlike the other transaction fields below, transactionCode is a
            # PLAIN child of transactionCoding in SEC's schema (no <value>
            # wrapper -- it carries no footnoteId sibling).
            coding = transaction.find("transactionCoding")
            transaction_code = (
                _element_text(coding, "transactionCode") if coding is not None else None
            )
            amounts = transaction.find("transactionAmounts")
            shares_text = (
                _wrapped_value_text(amounts, "transactionShares") if amounts is not None else None
            )
            price_text = (
                _wrapped_value_text(amounts, "transactionPricePerShare")
                if amounts is not None
                else None
            )
            acquired_disposed_code = (
                _wrapped_value_text(amounts, "transactionAcquiredDisposedCode")
                if amounts is not None
                else None
            )
            if (
                transaction_date is None
                or transaction_code is None
                or shares_text is None
                or price_text is None
                or acquired_disposed_code is None
            ):
                logger.warning(
                    "sec_form4_unparseable_transaction_row",
                    extra={"symbol": symbol, "accession_number": accession},
                )
                continue
            shares = float(shares_text)
            price_per_share = float(price_text)
            rows.append(
                {
                    "symbol": symbol,
                    "accession_number": accession,
                    "filing_date": filing_date_str,
                    "accepted_at": accepted_at,
                    "transaction_date": transaction_date,
                    "transaction_code": transaction_code,
                    "shares": shares,
                    "price_per_share": price_per_share,
                    "notional": shares * price_per_share,
                    "acquired_disposed_code": acquired_disposed_code,
                    "is_officer": is_officer,
                    "is_director": is_director,
                    "is_ten_percent_owner": is_ten_percent_owner,
                    "reporting_owner_cik": reporting_owner_cik,
                }
            )
    return rows


@dataclass(frozen=True)
class SecForm4Client(PeriodFetchSource):
    """``PeriodFetchSource`` for SEC Form 4 insider-transaction filings.

    The availability instant is ``acceptanceDateTime``, never ``transactionDate`` (lookahead):
    a trade is unknowable until EDGAR disseminates it; ``filingDate`` only buckets the cache.
    """

    clients: SharedClientPool
    # Cache namespace, not the availability client: a new one per cached-schema change, because
    # a closed quarter is served without a schema check.
    source_id: str = f"{CLIENT_SEC_FORM4}_accepted_at_owner_flags"
    period_grain: PeriodGrain = PeriodGrain.QUARTER
    artifact_suffix: str = ".parquet"
    clock: Callable[[], datetime] = utc_now

    def _edgar(self) -> HttpSecXbrlClient:
        return shared_sec_edgar_client(self.clients)

    def fetch_period(self, symbol: str, period: CachePeriod) -> pa.Table:
        edgar = self._edgar()
        windows = edgar.filers(symbol)
        issuer_ciks = {cik for window in windows for cik in window.ciks}

        rows: list[dict[str, object]] = []
        for filing in quarter_filings(edgar, windows, period):
            if filing.form != _FORM4:
                continue
            accession, filing_date_str = filing.accession_number, filing.filing_date
            accepted_at = filing.accepted_at
            accession_nodashes = accession.replace("-", "")
            # EDGAR registers the styled viewer path (e.g. "xslF345X06/form4.xml")
            # as primaryDocument; the raw XML always sits at the accession root
            # under that same basename, never under the viewer subdirectory.
            primary_document_basename = filing.primary_document.rsplit("/", 1)[-1]
            doc_url = _ARCHIVES_URL_TEMPLATE.format(
                cik=filing.cik,
                accession_nodashes=accession_nodashes,
                primary_document=primary_document_basename,
            )
            raw_xml = edgar.fetch_raw_document(doc_url)
            root = SafeElementTree.fromstring(raw_xml)
            # A registrant's submissions also list Form 4s it filed as owner of another company.
            issuer_cik = _element_text(root, "issuer/issuerCik")
            if issuer_cik is None or int(issuer_cik) not in issuer_ciks:
                logger.info(
                    "sec_form4_other_issuer",
                    extra={
                        "symbol": symbol,
                        "accession_number": accession,
                        "issuer_cik": issuer_cik,
                    },
                )
                continue
            rows.extend(
                _parse_transaction_rows(
                    root,
                    symbol=symbol,
                    accession=accession,
                    filing_date_str=filing_date_str,
                    accepted_at=accepted_at,
                )
            )

        return stamp_fetched_at(
            pa.Table.from_pylist(rows, schema=_EMPTY_TABLE_SCHEMA), self.clock()
        )

    def is_period_satisfied(self, symbol: str, period: CachePeriod, table: pa.Table) -> bool:
        # SEC's submissions feed is exhaustive per CIK, so an empty table is a confirmed
        # answer -- but only once the quarter is final (is_period_satisfied contract).
        _, period_end = quarter_bounds(period)
        return is_period_final_or_fresh(table, period_end, self.clock())
