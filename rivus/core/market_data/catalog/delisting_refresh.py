"""US equity ``delisting_date`` refresh planner.

Pure, zero-I/O, vendor-agnostic domain logic that decides which
blank-``delisting_date`` rows in ``us_equity_seed.csv`` can be safely retired.

The exchange symbol directory is the exchanges' own notice of what they list: a
ticker absent from it (suspended, delisted or renamed) is retired that day. A
reference-data delisting date only dates the retirement. Neither a reference
record that still says active nor a broker that still lists the name (it keeps
OTC-demoted tickers active) holds it back.

A single stale end-of-day bar date never retires a ticker. Existing
``delisting_date`` values in the seed are immutable and never overwritten.
"""

from __future__ import annotations

import csv
import datetime as dt
import io
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from rivus.core.market_data.catalog.seed_data import (
    _US_EQUITY_SEED_CSV,
    _US_EQUITY_SEED_HEADER,
    USEquitySeedEntry,
    validate_seed_header,
)

# An EOD vendor's final bar date matches the last tradeable session when it
# lands on or within this many calendar days before the reference delisting
# effective date (typically 0-3 days across weekends/holidays). Outside this
# window, the EOD date is either missing (404), stale from a prior company on a
# reused ticker, or a zero-volume carry row emitted past delisting.
EOD_ALIGNMENT_WINDOW_DAYS = 7


class BrokerAssetStatus(StrEnum):
    ACTIVE = "active"
    INACTIVE = "inactive"
    ABSENT = "absent"


class DelistingDecisionStatus(StrEnum):
    ALREADY_DELISTED = "already_delisted"
    CONFIRMED_DELISTED = "confirmed_delisted"
    ACTIVE = "active"
    INVALID_DATE = "invalid_date"


@dataclass(frozen=True)
class DelistingEvidence:
    """Multi-source listing evidence collected for one US equity seed row."""

    in_exchange_directory: bool
    broker_status: BrokerAssetStatus
    broker_tradable: bool
    reference_delisted_date: dt.date | None
    reference_active: bool
    eod_last_bar_date: dt.date | None


@dataclass(frozen=True)
class DelistingDecision:
    """Outcome of evaluating one US equity seed row against multi-source evidence."""

    symbol: str
    fetch_symbol: str
    status: DelistingDecisionStatus
    delisting_date: dt.date | None
    reason: str


@dataclass(frozen=True)
class DelistingRefreshPlan:
    """Deterministic seed-refresh plan produced without performing I/O."""

    csv_text: str
    decisions: tuple[DelistingDecision, ...]
    updated_symbols: tuple[str, ...]
    uncorroborated: tuple[DelistingDecision, ...]


@dataclass(frozen=True)
class ReusedTickerRepair:
    """One falsely-delisted active seed row repaired to its live listing."""

    symbol: str
    fetch_symbol: str
    old_listing_date: str | None
    old_delisting_date: str
    new_listing_date: str


@dataclass(frozen=True)
class ReusedTickerRepairPlan:
    """Deterministic reused-ticker repair plan over ``us_equity_seed.csv``."""

    csv_text: str
    repairs: tuple[ReusedTickerRepair, ...]


def normalize_us_ticker(raw: str) -> str:
    """Normalize an exchange/vendor US equity ticker to canonical hyphenated uppercase."""
    return raw.strip().upper().replace(".", "-")


def previous_weekday(day: dt.date) -> dt.date:
    """Return the immediately preceding weekday (Monday-Friday) strictly before ``day``."""
    candidate = day - dt.timedelta(days=1)
    while candidate.weekday() >= 5:
        candidate -= dt.timedelta(days=1)
    return candidate


def resolve_delisting_date(
    reference_delisted_date: dt.date,
    eod_last_bar_date: dt.date | None,
    listing_date: dt.date | None,
) -> dt.date | None:
    """Compute the inclusive last tradeable day for a corroborated delisted ticker.

    Uses ``eod_last_bar_date`` when it agrees with ``reference_delisted_date``
    within ``[reference_delisted_date - 7d, reference_delisted_date]``;
    otherwise uses the previous weekday before ``reference_delisted_date``
    (since a reference delisting timestamp marks the removal day rather than
    the final tradeable session). Returns ``None`` if the resulting date would
    precede ``listing_date`` even after checking ``reference_delisted_date``.
    """
    window_start = reference_delisted_date - dt.timedelta(days=EOD_ALIGNMENT_WINDOW_DAYS)
    if (
        eod_last_bar_date is not None
        and window_start <= eod_last_bar_date <= reference_delisted_date
    ):
        candidate = eod_last_bar_date
    else:
        candidate = previous_weekday(reference_delisted_date)

    if listing_date is not None and candidate < listing_date:
        if reference_delisted_date >= listing_date:
            return listing_date
        return None
    return candidate


def evaluate_us_equity_delisting(
    entry: USEquitySeedEntry,
    evidence: DelistingEvidence,
    *,
    as_of: dt.date,
) -> DelistingDecision:
    """Classify one seed entry: absence from the exchange directory retires it."""
    if entry.delisting_date is not None:
        return DelistingDecision(
            symbol=entry.symbol,
            fetch_symbol=entry.fetch_symbol,
            status=DelistingDecisionStatus.ALREADY_DELISTED,
            delisting_date=dt.date.fromisoformat(entry.delisting_date),
            reason="existing delisting_date preserved",
        )
    if evidence.in_exchange_directory:
        return DelistingDecision(
            symbol=entry.symbol,
            fetch_symbol=entry.fetch_symbol,
            status=DelistingDecisionStatus.ACTIVE,
            delisting_date=None,
            reason="listed in primary exchange symbol directory",
        )
    listing_date = dt.date.fromisoformat(entry.listing_date) if entry.listing_date else None
    notice_date = evidence.reference_delisted_date or as_of
    if notice_date > as_of:
        notice_date = as_of
    resolved = resolve_delisting_date(
        notice_date,
        evidence.eod_last_bar_date,
        listing_date,
    )
    if resolved is None or resolved > as_of:
        return DelistingDecision(
            symbol=entry.symbol,
            fetch_symbol=entry.fetch_symbol,
            status=DelistingDecisionStatus.INVALID_DATE,
            delisting_date=None,
            reason=(
                f"resolved delisting_date invalid relative to listing_date={entry.listing_date} "
                f"or as_of={as_of.isoformat()}"
            ),
        )

    eod_note = (
        f"eod_last_bar={evidence.eod_last_bar_date.isoformat()}"
        if evidence.eod_last_bar_date is not None
        else "eod_last_bar=none"
    )
    return DelistingDecision(
        symbol=entry.symbol,
        fetch_symbol=entry.fetch_symbol,
        status=DelistingDecisionStatus.CONFIRMED_DELISTED,
        delisting_date=resolved,
        reason=(
            f"absent_exchange_directory, broker={evidence.broker_status.value}, "
            f"reference_active={evidence.reference_active}, "
            f"reference_delisted={evidence.reference_delisted_date}, {eod_note}"
        ),
    )


def plan_us_equity_seed_delisting_refresh(
    seed_csv_text: str,
    evidence_by_symbol: Mapping[str, DelistingEvidence],
    *,
    as_of: dt.date,
    seed_path: Path = _US_EQUITY_SEED_CSV,
) -> DelistingRefreshPlan:
    """Plan an idempotent, monotonic ``delisting_date`` update over ``us_equity_seed.csv``."""
    reader = csv.DictReader(io.StringIO(seed_csv_text, newline=""))
    validate_seed_header(reader.fieldnames, _US_EQUITY_SEED_HEADER, seed_path)
    fields = list(reader.fieldnames or ())
    rows = list(reader)

    decisions: list[DelistingDecision] = []
    updated_symbols: list[str] = []
    uncorroborated: list[DelistingDecision] = []

    for row in rows:
        symbol = row["symbol"].strip()
        fetch_symbol = row["fetch_symbol"].strip()
        listing_raw = row["listing_date"].strip() or None
        delisting_raw = row["delisting_date"].strip() or None
        entry = USEquitySeedEntry(
            symbol=symbol,
            fetch_symbol=fetch_symbol,
            name=row["name"].strip(),
            exchange=row["exchange"].strip(),
            listing_date=listing_raw,
            delisting_date=delisting_raw,
        )
        if delisting_raw is not None:
            decision = DelistingDecision(
                symbol=symbol,
                fetch_symbol=fetch_symbol,
                status=DelistingDecisionStatus.ALREADY_DELISTED,
                delisting_date=dt.date.fromisoformat(delisting_raw),
                reason="existing delisting_date preserved",
            )
            decisions.append(decision)
            continue

        evidence = evidence_by_symbol.get(symbol)
        if evidence is None:
            raise KeyError(
                f"Missing delisting evidence for active US equity seed symbol {symbol!r}"
            )
        decision = evaluate_us_equity_delisting(entry, evidence, as_of=as_of)
        decisions.append(decision)

        if (
            decision.status is DelistingDecisionStatus.CONFIRMED_DELISTED
            and decision.delisting_date is not None
        ):
            row["delisting_date"] = decision.delisting_date.isoformat()
            updated_symbols.append(symbol)
        elif decision.status is DelistingDecisionStatus.INVALID_DATE:
            uncorroborated.append(decision)

    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)

    return DelistingRefreshPlan(
        csv_text=buffer.getvalue(),
        decisions=tuple(decisions),
        updated_symbols=tuple(updated_symbols),
        uncorroborated=tuple(uncorroborated),
    )


def plan_us_equity_reused_ticker_repairs(
    seed_csv_text: str,
    *,
    live_exchange_symbols: frozenset[str],
    active_reference_symbols: frozenset[str],
    active_eod_start_dates: Mapping[str, dt.date],
    seed_path: Path = _US_EQUITY_SEED_CSV,
) -> ReusedTickerRepairPlan:
    """Clear stale prior-company ``delisting_date`` cells on currently live reused tickers.

    A delisted seed row is repaired ONLY when all three independent authorities agree
    the ticker is actively trading today:
    1. Present in the live primary US exchange symbol directory.
    2. Present in the active reference-data ticker list.
    3. Present in the active EOD vendor directory with a valid ``start_date``.

    Genuinely delisted rows (absent from any authority) are untouched.
    """
    reader = csv.DictReader(io.StringIO(seed_csv_text, newline=""))
    validate_seed_header(reader.fieldnames, _US_EQUITY_SEED_HEADER, seed_path)
    fields = list(reader.fieldnames or ())
    rows = list(reader)

    repairs: list[ReusedTickerRepair] = []
    for row in rows:
        delisting_raw = row["delisting_date"].strip()
        if not delisting_raw:
            continue
        symbol = row["symbol"].strip()
        fetch_symbol = row["fetch_symbol"].strip()
        norm_fetch = normalize_us_ticker(fetch_symbol)
        norm_sym = normalize_us_ticker(symbol)
        if not (norm_fetch in live_exchange_symbols or norm_sym in live_exchange_symbols):
            continue
        if not (norm_fetch in active_reference_symbols or norm_sym in active_reference_symbols):
            continue
        active_start = active_eod_start_dates.get(norm_fetch) or active_eod_start_dates.get(
            norm_sym
        )
        if active_start is None:
            continue
        old_listing = row["listing_date"].strip() or None
        new_listing = active_start.isoformat()
        row["listing_date"] = new_listing
        row["delisting_date"] = ""
        repairs.append(
            ReusedTickerRepair(
                symbol=symbol,
                fetch_symbol=fetch_symbol,
                old_listing_date=old_listing,
                old_delisting_date=delisting_raw,
                new_listing_date=new_listing,
            )
        )

    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return ReusedTickerRepairPlan(csv_text=buffer.getvalue(), repairs=tuple(repairs))
