"""Point-in-time S&P 500 membership from 2013, rebuilt whole from github.com/fja05680/sp500 (MIT).

The ONLY writer of the ``SP500_MEMBERSHIP_STORE_ID`` basket. Every run replaces the stored
series, so upstream corrections apply to history too. Tickers only; no weight is invented.

A company that changed ticker is one identity under its CURRENT ticker for the whole history,
because the catalog and the bar vendor key by the current ticker. A delisted or acquired member
keeps its ticker; one whose ticker now belongs to another company is suffixed so it can never
resolve to that company's bars.
"""

from __future__ import annotations

import csv
import hashlib
import io
import logging
from dataclasses import dataclass
from datetime import date, datetime, timezone
from typing import Final

import requests

from rivus.core.contracts.rivus_constant import SP500_MEMBERSHIP_STORE_ID
from rivus.core.infra.storage.base import ABSENT_VERSION, ConditionalWriteBackend, StorageBackend
from rivus.core.market_data.bars.sources.us_equity_bar_source import GENERIC_US_EQUITY_PREFIX
from rivus.core.market_data.baskets.client import BasketClient, basket_cold_key, merge_definitions
from rivus.core.market_data.baskets.types import BasketConstituent, BasketDefinition, BasketSource
from rivus.core.market_data.hooks.live_fetch_hook import process_egress

logger = logging.getLogger(__name__)

SP500_TICKER_DATES_URL: Final = (
    "https://raw.githubusercontent.com/fja05680/sp500/master/S%26P%20500%20Ticker%20Intervals.csv"
)
SP500_MEMBERSHIP_FROM: Final = date(2013, 1, 1)
_REQUIRED_COLUMNS: Final[frozenset[str]] = frozenset({"ticker", "start_date", "end_date"})
# The index holds about 503 lines; anything outside this is a truncated or broken file.
_MEMBER_COUNT: Final = range(495, 511)
_TIMEOUT_SECONDS: Final = 60.0


@dataclass(frozen=True)
class TickerRename:
    old: str
    new: str
    effective: date


def _rename(old: str, new: str, effective: str) -> TickerRename:
    return TickerRename(old, new, date.fromisoformat(effective))


# Every same-security ticker change (or sole successor line) of a member since 2013.
SP500_RENAMES: Final[tuple[TickerRename, ...]] = (
    _rename("WPI", "ACT", "2013-01-24"),
    _rename("MHP", "MHFI", "2013-05-14"),
    _rename("NWSA", "TFCFA", "2013-07-01"),
    _rename("SAI", "LDOS", "2013-09-27"),
    _rename("WPO", "GHC", "2013-11-29"),
    _rename("LTD", "LB", "2013-12-02"),
    _rename("GOOG", "GOOGL", "2014-04-03"),
    _rename("WLP", "ANTM", "2014-12-03"),
    _rename("WAG", "WBA", "2014-12-31"),
    _rename("NU", "ES", "2015-02-19"),
    _rename("ACT", "AGN", "2015-06-15"),
    _rename("GCI", "TGNA", "2015-06-29"),
    _rename("ZMH", "ZBH", "2015-06-29"),
    _rename("MWV", "WRK", "2015-07-02"),
    _rename("KRFT", "KHC", "2015-07-06"),
    _rename("ACE", "CB", "2016-01-15"),
    _rename("MHFI", "SPGI", "2016-04-28"),
    _rename("CCE", "CCEP", "2016-05-31"),
    _rename("AA", "ARNC", "2016-11-01"),
    _rename("UA", "UAA", "2016-12-07"),
    _rename("UA-C", "UA", "2016-12-07"),
    _rename("YHOO", "AABA", "2017-06-19"),
    _rename("BHI", "BHGE", "2017-07-05"),
    _rename("TSO", "ANDV", "2017-08-01"),
    _rename("COH", "TPR", "2017-10-31"),
    _rename("Q", "IQV", "2017-11-15"),
    _rename("DLPH", "APTV", "2017-12-05"),
    _rename("PCLN", "BKNG", "2018-02-27"),
    _rename("HCN", "WELL", "2018-02-28"),
    _rename("CBG", "CBRE", "2018-03-20"),
    _rename("LUK", "JEF", "2018-05-24"),
    _rename("KORS", "CPRI", "2019-01-02"),
    _rename("FOX", "TFCF", "2019-03-19"),
    _rename("FOXA", "TFCFA", "2019-03-19"),
    _rename("DWDP", "DD", "2019-06-03"),
    _rename("HRS", "LHX", "2019-07-01"),
    _rename("TMK", "GL", "2019-08-08"),
    _rename("BHGE", "BKR", "2019-10-18"),
    _rename("HCP", "PEAK", "2019-11-05"),
    _rename("SYMC", "NLOK", "2019-11-05"),
    _rename("CBS", "VIAC", "2019-12-05"),
    _rename("BBT", "TFC", "2019-12-09"),
    _rename("JEC", "J", "2019-12-10"),
    _rename("FII", "FHI", "2020-02-03"),
    _rename("IR", "TT", "2020-03-02"),
    _rename("UTX", "RTX", "2020-04-03"),
    _rename("ARNC", "HWM", "2020-04-06"),
    _rename("CTL", "LUMN", "2020-09-18"),
    _rename("MYL", "VTRS", "2020-11-17"),
    _rename("WYN", "TNL", "2021-02-17"),
    _rename("LB", "BBWI", "2021-08-03"),
    _rename("COG", "CTRA", "2021-10-04"),
    _rename("WLTW", "WTW", "2022-01-10"),
    _rename("VIAC", "PARA", "2022-02-17"),
    _rename("HFC", "DINO", "2022-03-15"),
    _rename("ADS", "BFH", "2022-04-04"),
    _rename("DISCA", "WBD", "2022-04-11"),
    _rename("BLL", "BALL", "2022-05-10"),
    _rename("FB", "META", "2022-06-09"),
    _rename("ANTM", "ELV", "2022-06-28"),
    _rename("NLOK", "GEN", "2022-11-08"),
    _rename("FBHS", "FBIN", "2022-12-15"),
    _rename("SIVB", "SIVBQ", "2023-03-28"),
    _rename("FRC", "FRCB", "2023-05-03"),
    _rename("PKI", "RVTY", "2023-05-16"),
    _rename("FISV", "FI", "2023-06-07"),
    _rename("RE", "EG", "2023-07-10"),
    _rename("ABC", "COR", "2023-08-30"),
    _rename("CDAY", "DAY", "2024-02-01"),
    _rename("PEAK", "DOC", "2024-03-04"),
    _rename("FLT", "CPAY", "2024-03-25"),
    _rename("GPS", "GAP", "2024-08-22"),
    _rename("PARA", "PSKY", "2025-08-08"),
    _rename("FI", "FISV", "2025-11-11"),
    _rename("MMC", "MRSH", "2026-01-14"),
    _rename("BK", "BNY", "2026-05-21"),
    _rename("SATS", "ECHO", "2026-06-24"),
    _rename("EQR", "VMRK", "2026-08-18"),
    _rename("PSKY", "SKYD", "2026-10-06"),
)
# Departed members whose ticker another security has held since, by the day they left.
SP500_REUSED_TICKERS: Final[dict[str, date]] = {
    "PCS": date(2013, 5, 1),
    "S": date(2013, 7, 9),
    "DELL": date(2013, 10, 29),
    "NYX": date(2013, 11, 13),
    "LIFE": date(2014, 1, 24),
    "BEAM": date(2014, 5, 1),
    "LSI": date(2014, 5, 8),
    "BTU": date(2014, 9, 22),
    "AGN": date(2015, 3, 23),
    "LO": date(2015, 6, 12),
    "NE": date(2015, 7, 20),
    "DTV": date(2015, 7, 29),
    "PLL": date(2015, 8, 31),
    "ALTR": date(2015, 12, 29),
    "CB": date(2016, 1, 15),
    "POM": date(2016, 3, 30),
    "CAM": date(2016, 4, 4),
    "ADT": date(2016, 5, 3),
    "SNDK": date(2016, 5, 13),
    "TE": date(2016, 7, 1),
    "EMC": date(2016, 9, 8),
    "SE": date(2017, 2, 28),
    "DNB": date(2017, 4, 5),
    "BBBY": date(2017, 7, 26),
    "DOW": date(2017, 9, 1),
    "SPLS": date(2017, 9, 18),
    "CSRA": date(2018, 4, 4),
    "MON": date(2018, 6, 7),
    "PX": date(2018, 10, 31),
    "CA": date(2018, 11, 6),
    "NFX": date(2019, 2, 15),
    "APC": date(2019, 8, 9),
    "STI": date(2019, 12, 9),
    "INFO": date(2022, 3, 2),
    "ANSS": date(2025, 7, 18),
}


def current_ticker(ticker: str, as_of: date) -> str:
    """The ticker ``ticker`` (in force on ``as_of``) is known by today.

    Follows each rename that takes effect after ``as_of``, in date order, strictly later than the
    one before, so a ticker a different company took over later is left alone.
    """
    current, since = ticker, as_of
    for step in sorted(SP500_RENAMES, key=lambda r: r.effective):
        if step.old == current and step.effective > since:
            current, since = step.new, step.effective
    # A name reached by a rename is the current holder, never the departed one (ACE -> CB).
    left = SP500_REUSED_TICKERS.get(current) if current == ticker else None
    return f"{current}-DELISTED" if left is not None and as_of < left else current


def sp500_definitions(text: str) -> tuple[BasketDefinition, ...]:
    """One snapshot on ``SP500_MEMBERSHIP_FROM`` and one per later change day.

    ``start_date`` is the first member day and ``end_date`` the first non-member day.
    """
    reader = csv.DictReader(io.StringIO(text))
    fieldnames = reader.fieldnames
    missing = sorted(_REQUIRED_COLUMNS.difference(fieldnames or ()))
    if missing:
        raise ValueError(
            f"S&P 500 list: missing required columns {missing}; got header {fieldnames}"
        )
    spans = [
        (
            row["ticker"].strip().replace(".", "-"),
            date.fromisoformat(row["start_date"]),
            date.fromisoformat(row["end_date"]) if row["end_date"] else date.max,
        )
        for row in reader
    ]
    changes = {day for _, start, end in spans for day in (start, end) if day != date.max}
    days = sorted({SP500_MEMBERSHIP_FROM, *(d for d in changes if d > SP500_MEMBERSHIP_FROM)})
    definitions = []
    for day in days:
        held = [ticker for ticker, start, end in spans if start <= day < end]
        members = sorted({current_ticker(ticker, day) for ticker in held})
        if len(members) != len(held) or len(members) not in _MEMBER_COUNT:
            raise ValueError(
                f"S&P 500 list on {day}: {len(held)} rows, {len(members)} distinct members; "
                f"expected the same number in {_MEMBER_COUNT.start}..{_MEMBER_COUNT.stop - 1}"
            )
        definitions.append(
            BasketDefinition(
                etf_instrument_id=SP500_MEMBERSHIP_STORE_ID,
                period_end=day,
                filed_at=datetime(day.year, day.month, day.day, tzinfo=timezone.utc),
                source=BasketSource.STATIC_CHANGELOG,
                constituents=tuple(
                    BasketConstituent(f"{GENERIC_US_EQUITY_PREFIX}:{ticker}", None, None, None)
                    for ticker in members
                ),
                accession_number=f"sp500_changelog|{day.isoformat()}",
            )
        )
    return tuple(definitions)


def publish_sp500_membership(client: BasketClient, backend: StorageBackend) -> None:
    """Fetch the list and replace the cold object (conditional write), then the hot copy.

    The upstream branch is unpinned and each run replaces history, so every distinct source file
    is also kept under its hash.
    """
    process_egress().require("publish_sp500_membership")
    if not isinstance(backend, ConditionalWriteBackend):
        raise TypeError(f"{type(backend).__name__} has no conditional writes; cannot publish")
    response = requests.get(SP500_TICKER_DATES_URL, timeout=_TIMEOUT_SECONDS)
    response.raise_for_status()
    definitions = sp500_definitions(response.text)
    source = response.text.encode()
    backend.write_bytes(f"basket/sp500_source/{hashlib.sha256(source).hexdigest()}.csv", source)
    buffer = io.BytesIO()
    merge_definitions(None, definitions).to_parquet(buffer, index=False)
    key = basket_cold_key(SP500_MEMBERSHIP_STORE_ID)
    version = backend.read_bytes_with_version(key)[1] if backend.exists(key) else ABSENT_VERSION
    backend.write_bytes_if_match(key, buffer.getvalue(), version)
    client.install_hot_copy(SP500_MEMBERSHIP_STORE_ID, buffer.getvalue())
    # The upstream list is hand-maintained and can lag the index by months.
    logger.info(
        "sp500_membership_published",
        extra={
            "snapshots": len(definitions),
            "upstream_last_change": definitions[-1].period_end.isoformat(),
        },
    )
