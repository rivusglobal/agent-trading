"""BLS first prints, read from the archived news releases on bls.gov.

A release page is the text as issued and states its own embargo time. CPI and PPI take the
seasonally adjusted month-on-month change, payrolls the month's change in thousands of jobs.
A release that states no one-month figure (CPI for November 2025 covered two months) has no
first print.

Every page is a request to bls.gov, so a run reads only the releases inside its window and the
``SURPRISE_TREND_WINDOW`` first prints before them.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from datetime import date, datetime, timezone

from rivus.adapters.macro.constant import (
    BLS_ARCHIVE_URL,
    BLS_ROOT_URL,
    ET,
    MACRO_HISTORY_FIRST_YEAR,
    SURPRISE_TREND_WINDOW,
)
from rivus.adapters.macro.http import page_text, required_text
from rivus.adapters.macro.types import FirstPrint, HttpGet

logger = logging.getLogger(__name__)

_MONTH = r"January|February|March|April|May|June|July|August|September|October|November|December"
_DASH = r"(?:--|-|–|—|\ufffd)"
_EMBARGO = re.compile(
    r"embargoed.{0,40}?until.{0,40}?(\d{1,2}:\d{2}) ([ap])\.m\. \(E[SD]?T\),? "
    rf"(?:\w+day,? )?({_MONTH}),? (\d{{1,2}}),? (\d{{4}})",
    re.IGNORECASE,
)
_UP = r"increased|rose|advanced|climbed|jumped|moved up|edged up|inched up"
_DOWN = r"fell|declined|decreased|dropped|moved down|edged down|inched down"
_UNCHANGED = (
    rf"(?:was|remained) (?:unchanged|flat)"
    rf"(?: from (?:{_MONTH}|the (?:previous|preceding) month))?"
)
_CHANGE = rf"(?:(?:(?P<up>{_UP})|(?P<down>{_DOWN})) (?P<value>\d+\.\d) percent|{_UNCHANGED})"
_SEASONALLY_ADJUSTED = r"(?: on a seasonally adjusted basis|, seasonally adjusted)"
_PRICE_CHANGE = (
    rf"{_CHANGE}(?:"
    rf"(?: on a seasonally adjusted basis|, seasonally adjusted,?)? in (?P<month>{_MONTH})"
    rf"|{_SEASONALLY_ADJUSTED}(?=[,;.])"
    rf")"
)
_CPI = re.compile(rf"\(CPI-U\) {_PRICE_CHANGE}", re.IGNORECASE)
_PPI = re.compile(rf"for final demand {_PRICE_CHANGE}", re.IGNORECASE)
_CPI_MONTH = re.compile(rf"CONSUMER PRICE INDEX\s*{_DASH}\s*({_MONTH})\s+(\d{{4}})", re.IGNORECASE)
_PPI_MONTH = re.compile(
    rf"PRODUCER PRICE INDEX(?:ES)?\s*{_DASH}\s*({_MONTH})\s+(\d{{4}})", re.IGNORECASE
)
_MULTI_MONTH = re.compile(
    r"\(CPI-U\) [^.]{0,20}\.\d percent[^.]{0,60}over the \d months", re.IGNORECASE
)
_PAYROLLS = re.compile(
    rf"nonfarm payroll employment (?:(?:(?P<up>{_UP})|(?P<down>{_DOWN}))(?: sharply)? by "
    r"(?P<amount>\d+(?:\.\d+)? million|\d[\d,]*)|[^().]{0,80}?\((?P<signed>[+-]\d[\d,]*)\))",
    re.IGNORECASE,
)
_PAYROLLS_MONTH = re.compile(
    rf"THE EMPLOYMENT SITUATION\s*{_DASH}\s*({_MONTH})\s+(\d{{4}})", re.IGNORECASE
)


def _search(pattern: re.Pattern[str], text: str, url: str) -> re.Match[str]:
    match = pattern.search(text)
    if match is None:
        raise ValueError(f"BLS release {url} does not match {pattern.pattern!r}")
    return match


def _first_print(
    text: str,
    url: str,
    month_name: str,
    actual: float,
    header_year: int | None = None,
) -> FirstPrint:
    clock, meridiem, month, day, year = _search(_EMBARGO, text, url).groups()
    local = datetime.strptime(
        f"{clock} {meridiem}M {month.title()} {day} {year}", "%I:%M %p %B %d %Y"
    )
    number = datetime.strptime(month_name.title(), "%B").month
    # A release follows its month, so a later month means last year's.
    ref_year = local.year if number < local.month else local.year - 1
    if header_year is not None and header_year != ref_year:
        raise ValueError(
            f"BLS release {url} header year {header_year} disagrees with "
            f"embargo date {local.date()}"
        )
    return FirstPrint(
        release_ts=local.replace(tzinfo=ET).astimezone(timezone.utc),
        ref_period=date(ref_year, number, 1),
        actual=actual,
    )


def _price_release(
    pattern: re.Pattern[str],
    header: re.Pattern[str],
    text: str,
    url: str,
) -> FirstPrint:
    match = _search(pattern, text, url)
    header_match = header.search(text)
    inline_month = match["month"]
    if inline_month is not None:
        month_name = inline_month
        if header_match is not None and header_match[1].lower() != inline_month.lower():
            raise ValueError(
                f"BLS release {url} month {inline_month!r} disagrees with "
                f"header {header_match[0]!r}"
            )
    elif header_match is None:
        raise ValueError(f"BLS release {url} does not match {header.pattern!r}")
    else:
        month_name = header_match[1]
    header_year = int(header_match[2]) if header_match is not None else None
    actual = 0.0 if match["value"] is None else float(match["value"])
    return _first_print(
        text,
        url,
        month_name,
        -actual if match["down"] else actual,
        header_year=header_year,
    )


def parse_cpi_release(page: str, url: str) -> FirstPrint | None:
    text = page_text(page)
    return None if _MULTI_MONTH.search(text) else _price_release(_CPI, _CPI_MONTH, text, url)


def parse_ppi_release(page: str, url: str) -> FirstPrint:
    return _price_release(_PPI, _PPI_MONTH, page_text(page), url)


def parse_payrolls_release(page: str, url: str) -> FirstPrint:
    text = page_text(page)
    match = _search(_PAYROLLS, text, url)
    if match["signed"] is not None:
        thousands = float(match["signed"].replace(",", "")) / 1000.0
    else:
        amount = match["amount"].replace(",", "").lower()
        millions = amount.removesuffix(" million")
        size = float(millions) * 1000.0 if millions != amount else float(amount) / 1000.0
        thousands = -size if match["down"] else size
    header = _search(_PAYROLLS_MONTH, text, url)
    return _first_print(text, url, header[1], thousands, header_year=int(header[2]))


def _first_prints(
    release: str,
    since: date,
    now: datetime,
    get: HttpGet,
    parse: Callable[[str, str], FirstPrint | None],
) -> tuple[FirstPrint, ...]:
    index = BLS_ARCHIVE_URL.format(release=release)
    link = rf'href="(/news\.release/archives/{release}_(\d{{8}})\.htm)"'
    links = re.findall(link, required_text(index, get))
    if not links:
        raise ValueError(f"BLS archive {index} lists no releases")
    today = now.astimezone(ET).date()
    newest_first = sorted(
        ((datetime.strptime(stamp, "%m%d%Y").date(), path) for path, stamp in dict(links).items()),
        reverse=True,
    )
    listed = [(day, path) for day, path in newest_first if day <= today]
    listed = [(day, path) for day, path in listed if day.year >= MACRO_HISTORY_FIRST_YEAR]
    if not listed or listed[0][0] < since:
        return ()
    prints: list[FirstPrint] = []
    priors = 0
    for released, path in listed:
        if priors == SURPRISE_TREND_WINDOW:
            break
        url = BLS_ROOT_URL + path
        first = parse(required_text(url, get), url)
        if first is None:
            logger.warning("macro_bls_release_without_one_month_figure", extra={"url": url})
        elif first.release_ts <= now:
            prints.append(first)
            priors += released < since
    return tuple(sorted(prints, key=lambda p: p.release_ts))


def fetch_cpi(since: date, now: datetime, get: HttpGet) -> tuple[FirstPrint, ...]:
    return _first_prints("cpi", since, now, get, parse_cpi_release)


def fetch_ppi(since: date, now: datetime, get: HttpGet) -> tuple[FirstPrint, ...]:
    return _first_prints("ppi", since, now, get, parse_ppi_release)


def fetch_nfp(since: date, now: datetime, get: HttpGet) -> tuple[FirstPrint, ...]:
    return _first_prints("empsit", since, now, get, parse_payrolls_release)
