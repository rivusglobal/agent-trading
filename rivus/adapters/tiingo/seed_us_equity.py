"""Regenerate the S&P 500 ever-member rows of ``us_equity_seed.csv``.

``python -m rivus.adapters.tiingo.seed_us_equity`` adds seed rows for ever-members absent from
the checked-in Nasdaq Trader snapshot and repairs dates taken from the wrong company under a
reused ticker, from the static inputs only (no network). Deterministic and idempotent.
"""

from __future__ import annotations

import csv
import datetime as dt
import io
import logging
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from rivus.core.infra.log.third_party import quiet_third_party_loggers
from rivus.core.market_data import catalog
from rivus.core.market_data.catalog.seed_data import (
    resolve_sp500_members_csv,
    resolve_us_equity_seed_csv,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# S&P 500 ever-members: add catalog rows absent from the seed (and repair rows
# whose dates came from the wrong company under a reused ticker).
#
# Inputs are checked-in static files under ``rivus/core/market_data/catalog/data/inputs/``:
#   - ``sp500_members.csv``  (symbol, name, last_member_date, source_url, fetched_on)
#   - ``tiingo_supported_tickers_sp500_extract.csv`` (every Tiingo row for a member
#     ticker, duplicates included, plus ``fetched_on``)
# Names come from the membership file (Tiingo carries none); dates come ONLY from
# Tiingo ``startDate`` / ``endDate``.
#
# One catalog row per symbol: when Tiingo lists several companies under one
# ticker, the row whose [startDate, endDate] covers the member's last membership
# date is the member's. Zero or several covering rows is NOT guessed: the
# symbol is returned as :class:`Unresolved` and :func:`require_resolved` raises.

ACTIVE_GRACE_DAYS = 7  # Tiingo EOD reporting lag: an endDate this close is "still trading"
TIINGO_EXCHANGE_TO_SEED_CODE = {
    "NYSE": "N",
    "NASDAQ": "Q",
    "NYSE ARCA": "P",
    "NYSE MKT": "A",
    "NYSE AMERICAN": "A",
    "AMEX": "A",
    "BATS": "Z",
}
_STOCK_ASSET_TYPE = "Stock"


class UnresolvedReason(StrEnum):
    NO_TIINGO_ROW = "no Tiingo row for the ticker"
    NO_COVERING_ROW = "no Tiingo row covers the last membership date"
    AMBIGUOUS = "several Tiingo rows cover the last membership date"
    UNMAPPED_EXCHANGE = "Tiingo exchange has no seed exchange code"


@dataclass(frozen=True)
class SpMember:
    symbol: str
    name: str
    last_member_date: dt.date


@dataclass(frozen=True)
class TiingoListing:
    ticker: str
    exchange: str
    asset_type: str
    start_date: dt.date
    end_date: dt.date


@dataclass(frozen=True)
class Unresolved:
    symbol: str
    reason: UnresolvedReason


@dataclass(frozen=True)
class EverMemberResult:
    csv_text: str
    added: tuple[str, ...]
    repaired: tuple[str, ...]
    unresolved: tuple[Unresolved, ...]


class UnresolvedMembersError(RuntimeError):
    """Raised by :func:`require_resolved` when any member could not be resolved."""


def parse_members(rows: list[dict[str, str]]) -> tuple[SpMember, ...]:
    return tuple(
        SpMember(
            symbol=row["symbol"].strip(),
            name=row["name"].strip(),
            last_member_date=dt.date.fromisoformat(row["last_member_date"]),
        )
        for row in rows
    )


def parse_tiingo_listings(rows: list[dict[str, str]]) -> dict[str, tuple[TiingoListing, ...]]:
    """Group every Tiingo row by upper-cased ticker, duplicates preserved."""
    grouped: dict[str, list[TiingoListing]] = {}
    for row in rows:
        listing = TiingoListing(
            ticker=row["ticker"].strip().upper(),
            exchange=row["exchange"].strip(),
            asset_type=row["assetType"].strip(),
            start_date=dt.date.fromisoformat(row["startDate"]),
            end_date=dt.date.fromisoformat(row["endDate"]),
        )
        grouped.setdefault(listing.ticker, []).append(listing)
    return {ticker: tuple(listings) for ticker, listings in grouped.items()}


def select_listing(
    member: SpMember, listings: tuple[TiingoListing, ...]
) -> TiingoListing | Unresolved:
    """The one Tiingo row covering the member's last membership date, else Unresolved."""
    if not listings:
        return Unresolved(member.symbol, UnresolvedReason.NO_TIINGO_ROW)
    floor = member.last_member_date - dt.timedelta(days=ACTIVE_GRACE_DAYS)
    covering = [
        listing
        for listing in listings
        if listing.asset_type == _STOCK_ASSET_TYPE
        and listing.start_date <= member.last_member_date
        and listing.end_date >= floor
    ]
    if not covering:
        return Unresolved(member.symbol, UnresolvedReason.NO_COVERING_ROW)
    if len(covering) > 1:
        return Unresolved(member.symbol, UnresolvedReason.AMBIGUOUS)
    return covering[0]


def _row_dates(listing: TiingoListing, snapshot_date: dt.date) -> tuple[str, str]:
    """(listing_date, delisting_date) a Tiingo row implies; blank delisting = still trading."""
    delisted = listing.end_date < snapshot_date - dt.timedelta(days=ACTIVE_GRACE_DAYS)
    return listing.start_date.isoformat(), listing.end_date.isoformat() if delisted else ""


def add_ever_members(
    seed_csv_text: str,
    members: tuple[SpMember, ...],
    listings_by_ticker: dict[str, tuple[TiingoListing, ...]],
    snapshot_date: dt.date,
) -> EverMemberResult:
    """Add seed rows for members absent from the seed; repair wrong-company dates.

    A present row is repaired only when its dates exactly equal those of a
    *different* Tiingo row for the same ticker (the reused-ticker signature);
    dates matching no Tiingo row (curated) are left alone. Idempotent.
    """
    reader = csv.DictReader(io.StringIO(seed_csv_text))
    fields = list(reader.fieldnames or ())
    rows = list(reader)
    by_symbol = {row["symbol"]: row for row in rows}
    added: list[str] = []
    repaired: list[str] = []
    unresolved: list[Unresolved] = []
    for member in members:
        listings = listings_by_ticker.get(member.symbol.upper(), ())
        chosen = select_listing(member, listings)
        present = by_symbol.get(member.symbol)
        if isinstance(chosen, Unresolved):
            if present is None:
                unresolved.append(chosen)
            continue
        listing_date, delisting_date = _row_dates(chosen, snapshot_date)
        if present is None:
            code = TIINGO_EXCHANGE_TO_SEED_CODE.get(chosen.exchange)
            if code is None:
                unresolved.append(Unresolved(member.symbol, UnresolvedReason.UNMAPPED_EXCHANGE))
                continue
            row = {
                "symbol": member.symbol,
                "fetch_symbol": member.symbol,
                "name": member.name,
                "security_type": "STOCK",
                "exchange": code,
                "listing_date": listing_date,
                "delisting_date": delisting_date,
            }
            rows.append(row)
            by_symbol[member.symbol] = row
            added.append(member.symbol)
            continue
        current = (present["listing_date"].strip(), present["delisting_date"].strip())
        other_row_dates = {
            _row_dates(other, snapshot_date) for other in listings if other != chosen
        }
        if current != (listing_date, delisting_date) and current in other_row_dates:
            present["listing_date"], present["delisting_date"] = listing_date, delisting_date
            repaired.append(member.symbol)

    rows.sort(key=lambda row: row["symbol"])
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return EverMemberResult(buffer.getvalue(), tuple(added), tuple(repaired), tuple(unresolved))


def require_resolved(result: EverMemberResult) -> None:
    if result.unresolved:
        detail = ", ".join(f"{u.symbol} ({u.reason.value})" for u in result.unresolved)
        raise UnresolvedMembersError(f"{len(result.unresolved)} S&P members unresolved: {detail}")


def main() -> None:
    """Regenerate ``us_equity_seed.csv`` in place from the checked-in static inputs.

    Writes the resolved rows, THEN raises if any member is unresolved.
    """
    quiet_third_party_loggers()
    data_dir = Path(catalog.__file__).parent / "data"
    seed_path = resolve_us_equity_seed_csv(data_dir)
    with resolve_sp500_members_csv(data_dir / "inputs").open(
        newline="", encoding="utf-8"
    ) as handle:
        members = parse_members(list(csv.DictReader(handle)))
    with (data_dir / "inputs" / "tiingo_supported_tickers_sp500_extract.csv").open(
        newline="", encoding="utf-8"
    ) as handle:
        extract = list(csv.DictReader(handle))
    snapshot_dates = {row["fetched_on"] for row in extract}
    if len(snapshot_dates) != 1:
        raise ValueError(f"Tiingo extract must carry one fetched_on, got {sorted(snapshot_dates)}")
    result = add_ever_members(
        seed_path.read_text(encoding="utf-8"),
        members,
        parse_tiingo_listings(extract),
        dt.date.fromisoformat(snapshot_dates.pop()),
    )
    seed_path.write_text(result.csv_text, encoding="utf-8")
    logger.info(
        "us_equity_seed_ever_members",
        extra={
            "added": list(result.added),
            "repaired": list(result.repaired),
            "unresolved": [f"{u.symbol}:{u.reason.name}" for u in result.unresolved],
        },
    )
    require_resolved(result)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
