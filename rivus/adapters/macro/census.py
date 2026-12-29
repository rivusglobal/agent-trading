"""Census advance retail sales first prints, read from the archived advance-release tables.

census.gov keeps one spreadsheet per data month and has rewritten some of them after their
release (annual revisions, restatements). A file counts as the first print only when its
``Last-Modified`` day is the day the Census release calendar gives for that data month;
otherwise the month has no first print here and is logged.
"""

from __future__ import annotations

import io
import logging
import re
import struct
import zipfile
import zlib
from collections.abc import Callable, Sequence
from datetime import date, datetime, timedelta, timezone
from functools import partial
from typing import TypeVar

import openpyxl
import xlrd

from rivus.adapters.macro.constant import (
    CENSUS_ADVANCE_TABLE_URL,
    CENSUS_CALENDAR_SHEET,
    CENSUS_FIRST_XLSX_YEAR,
    CENSUS_RELEASE_DATES_URL,
    CENSUS_RELEASE_TIME_ET,
    CENSUS_TABLE_SHEET,
    ET,
    MACRO_HISTORY_FIRST_YEAR,
)
from rivus.adapters.macro.types import FirstPrint, HttpGet

logger = logging.getLogger(__name__)

Row = Sequence[object]
T = TypeVar("T")

_STRICT_NAMESPACES = (
    (
        b"http://purl.oclc.org/ooxml/spreadsheetml/main",
        b"http://schemas.openxmlformats.org/spreadsheetml/2006/main",
    ),
    (
        b"http://purl.oclc.org/ooxml/officeDocument/relationships",
        b"http://schemas.openxmlformats.org/officeDocument/2006/relationships",
    ),
)


def _transitional_xlsx(content: bytes) -> bytes:
    """Some tables are saved as Strict OOXML, which openpyxl cannot read; rename its schemas."""
    out = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(content)) as source, zipfile.ZipFile(out, "w") as target:
        for name in source.namelist():
            part = source.read(name)
            for strict, transitional in _STRICT_NAMESPACES:
                part = part.replace(strict, transitional)
            target.writestr(name, part)
    return out.getvalue()


def _sheet_rows(content: bytes, prefix: str) -> list[Row]:
    """Rows of the one sheet named ``prefix...`` in an ``.xlsx`` or legacy ``.xls`` workbook."""
    if content.startswith(b"PK"):
        book = openpyxl.load_workbook(
            io.BytesIO(_transitional_xlsx(content)), read_only=True, data_only=True
        )
        name = next(n for n in book.sheetnames if n.startswith(prefix))
        return list(book[name].iter_rows(values_only=True))
    legacy = xlrd.open_workbook(file_contents=content)
    sheet = legacy.sheet_by_name(next(n for n in legacy.sheet_names() if n.startswith(prefix)))
    return [sheet.row_values(i) for i in range(sheet.nrows)]


def _read_file(content: bytes, prefix: str, read: Callable[[list[Row]], T], url: str) -> T:
    """``read`` over the named sheet; a parser's failure on a vendor file is a ``ValueError``.

    openpyxl, xlrd and zipfile raise their own types, several of which the ingestion executor
    does not isolate.
    """
    try:
        return read(_sheet_rows(content, prefix))
    except (
        xlrd.XLRDError,
        xlrd.compdoc.CompDocError,  # damaged .xls container; not an XLRDError
        zipfile.BadZipFile,
        zlib.error,
        struct.error,
        SyntaxError,  # both XML parsers' ParseError
        AssertionError,  # xlrd on corrupt records
        StopIteration,
        TypeError,
    ) as exc:
        raise ValueError(f"Census file {url} cannot be read: {exc!r}") from exc


def release_days(rows: Sequence[Row]) -> dict[date, date]:
    """``{data month: release day}`` from the calendar's year-by-release-month grid.

    Releases are one per data month in order, including through shutdown delays (a cell may
    hold two days, or ``N/A``), so the k-th day from January 2014 covers December 2013 plus k.
    """
    days: list[date] = []
    for row in rows:
        year = row[0] if row else None
        if not isinstance(year, (int, float)) or year < MACRO_HISTORY_FIRST_YEAR:
            continue
        for month, cell in enumerate(row[1:13], start=1):
            text = str(int(cell)) if isinstance(cell, (int, float)) else str(cell)
            days.extend(date(int(year), month, int(d)) for d in re.findall(r"\d+", text))
    if not days:
        raise ValueError(f"Census calendar lists no release since {MACRO_HISTORY_FIRST_YEAR}")
    first = (MACRO_HISTORY_FIRST_YEAR - 1) * 12 + 11
    return {date((first + k) // 12, (first + k) % 12 + 1, 1): day for k, day in enumerate(days)}


def advance_change(rows: Sequence[Row], month: date) -> float:
    """Month-on-month percent change of seasonally adjusted retail and food services sales."""
    column = next(
        i for row in rows for i, cell in enumerate(row) if str(cell).startswith("Adjusted")
    )
    header = next(str(row[column]) for row in rows if str(row[column]).startswith(f"{month:%b}"))
    total = next(row for row in rows if str(row[1]).strip().startswith("total"))
    current, prior = total[column], total[column + 1]
    if not isinstance(current, (int, float)) or not isinstance(prior, (int, float)):
        raise TypeError(f"Census table {month:%Y-%m} has no total under column {header!r}")
    return 100.0 * (current / prior - 1.0)


def _release_ts(day: date, written: datetime | None) -> datetime | None:
    """The first-print instant of a file last written at ``written``; None if rewritten."""
    if written is None or written.astimezone(ET).date() != day:
        return None
    embargo = datetime.combine(day, CENSUS_RELEASE_TIME_ET, tzinfo=ET)
    # Written well after the embargo on release day: nobody could have this file earlier.
    late = written - embargo > timedelta(hours=1)
    return (written if late else embargo).astimezone(timezone.utc)


def fetch_retail_sales(since: date, now: datetime, get: HttpGet) -> tuple[FirstPrint, ...]:
    calendar = get(CENSUS_RELEASE_DATES_URL)
    if calendar is None:
        raise ValueError(f"Census has no release calendar at {CENSUS_RELEASE_DATES_URL}")
    prints: list[FirstPrint] = []
    unavailable: list[str] = []
    days = _read_file(
        calendar.content, CENSUS_CALENDAR_SHEET, release_days, CENSUS_RELEASE_DATES_URL
    )
    for month, day in days.items():
        embargo = datetime.combine(day, CENSUS_RELEASE_TIME_ET, tzinfo=ET)
        if day.year < since.year or embargo > now:
            continue
        extension = "xlsx" if month.year >= CENSUS_FIRST_XLSX_YEAR else "xls"
        url = CENSUS_ADVANCE_TABLE_URL.format(yymm=f"{month:%y%m}", extension=extension)
        page = get(url)
        release_ts = None if page is None else _release_ts(day, page.last_modified)
        if page is None or release_ts is None:
            unavailable.append(f"{month:%Y-%m}")
            continue
        read = partial(advance_change, month=month)
        change = _read_file(page.content, CENSUS_TABLE_SHEET, read, url)
        prints.append(FirstPrint(release_ts=release_ts, ref_period=month, actual=change))
    if unavailable:
        logger.warning("macro_retail_first_print_unavailable", extra={"months": unavailable})
        if not prints:
            raise ValueError(f"Census serves no first-print file for any of {unavailable}")
    return tuple(prints)
