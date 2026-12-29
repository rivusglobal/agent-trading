"""BEA first prints, read from the archived news releases on bea.gov.

A release page is the text as issued and states its own embargo time. GDP takes the advance
(or, after a shutdown, initial) estimate; PCE takes the month-on-month PCE price index change.
"""

from __future__ import annotations

import html
import re
from collections.abc import Callable
from datetime import date, datetime, timezone

from rivus.adapters.macro.constant import (
    BEA_ARCHIVE_URL,
    BEA_GDP_PRODUCT_ID,
    BEA_MAX_ARCHIVE_PAGES,
    BEA_PERSONAL_INCOME_PRODUCT_ID,
    BEA_ROOT_URL,
    ET,
)
from rivus.adapters.macro.http import page_text, required_text
from rivus.adapters.macro.types import FirstPrint, HttpGet

_RELEASE_LINK = re.compile(r'href="(/news/(\d{4})/[^"]+)"')
_TITLE = re.compile(r"(?s)<title>(.*?)</title>")
_EMBARGO = re.compile(
    r"EMBARGOED (?:UNTIL(?: RELEASE AT)?|FOR RELEASE:)\s*(\d{1,2}:\d{2}) ([AP])\.?M\.? "
    r"E[SD]T,? \w+,? (\w+) (\d{1,2}), (\d{4})",
    re.IGNORECASE,
)
_GDP = re.compile(
    r"Real gross domestic product\b.{0,250}?(increased|decreased) at an annual rate of "
    r"(\d+\.\d) percent in the (first|second|third|fourth) quarter"
)
_PCE = re.compile(
    r"(?:PCE price index|price index for PCE)(?: for \w+)? "
    r"(?:(increased|decreased) (less than )?(\d+\.\d) percent(?! from \w+ (?:a|one) year)"
    r"|was unchanged|had no change)"
)
# "Personal Income and Outlays, October and November 2025" describes its later month;
# "Personal Income, February 2019; Personal Outlays, January 2019" its outlays month.
_OUTLAYS_MONTH = re.compile(r"Outlays[,:]? (?:\w+ and )?([A-Z]\w+),? (\d{4})")
_QUARTER_MONTH = {"first": 1, "second": 4, "third": 7, "fourth": 10}


def _search(pattern: re.Pattern[str], text: str, url: str) -> re.Match[str]:
    match = pattern.search(text)
    if match is None:
        raise ValueError(f"BEA release {url} does not match {pattern.pattern!r}")
    return match


def _release_ts(text: str, url: str) -> datetime:
    clock, meridiem, month, day, year = _search(_EMBARGO, text, url).groups()
    local = datetime.strptime(
        f"{clock} {meridiem}M {month.title()} {day} {year}", "%I:%M %p %B %d %Y"
    )
    return local.replace(tzinfo=ET).astimezone(timezone.utc)


def parse_gdp_release(page: str, url: str) -> FirstPrint:
    text = page_text(page)
    verb, value, quarter = _search(_GDP, text, url).groups()
    release_ts = _release_ts(text, url)
    # An estimate follows its quarter, so a later start month means last year's quarter.
    start_month = _QUARTER_MONTH[quarter]
    year = release_ts.year if start_month < release_ts.month else release_ts.year - 1
    return FirstPrint(
        release_ts=release_ts,
        ref_period=date(year, start_month, 1),
        actual=float(value) if verb == "increased" else -float(value),
    )


def parse_pce_release(page: str, url: str) -> FirstPrint:
    text = page_text(page)
    title = " ".join(html.unescape(_search(_TITLE, page, url)[1]).split())
    month, year = _search(_OUTLAYS_MONTH, title, url).groups()
    verb, less_than, value = _search(_PCE, text, url).groups()
    # "Less than 0.1 percent" and "unchanged" both print as 0.0 at the headline precision.
    actual = 0.0
    if verb is not None and less_than is None:
        actual = float(value) if verb == "increased" else -float(value)
    return FirstPrint(
        release_ts=_release_ts(text, url),
        ref_period=datetime.strptime(f"{month} {year}", "%B %Y").date(),
        actual=actual,
    )


def _release_paths(product: int, since_year: int, get: HttpGet) -> tuple[str, ...]:
    """Release paths of ``product`` published in ``since_year`` or later, newest first."""
    paths: dict[str, None] = {}
    for page in range(BEA_MAX_ARCHIVE_PAGES):
        url = BEA_ARCHIVE_URL.format(product=product, page=page)
        links = _RELEASE_LINK.findall(required_text(url, get))
        if not links and page == 0:
            raise ValueError(f"BEA archive {url} lists no releases")
        paths.update({path: None for path, year in links if int(year) >= since_year})
        if not links or min(int(year) for _, year in links) < since_year:
            return tuple(paths)
    raise ValueError(f"BEA archive of product {product} exceeds {BEA_MAX_ARCHIVE_PAGES} pages")


def _first_prints(
    product: int,
    since_year: int,
    get: HttpGet,
    wanted: Callable[[str], bool],
    parse: Callable[[str, str], FirstPrint],
) -> tuple[FirstPrint, ...]:
    urls = [
        BEA_ROOT_URL + path
        for path in _release_paths(product, since_year, get)
        if wanted(path.rsplit("/", 1)[1])
    ]
    return tuple(
        sorted((parse(required_text(u, get), u) for u in urls), key=lambda p: p.release_ts)
    )


def _is_first_gdp_estimate(slug: str) -> bool:
    return "advance" in slug or "initial" in slug


def _is_outlays_release(slug: str) -> bool:
    return "outlays" in slug and "data-update" not in slug


def fetch_gdp(since: date, now: datetime, get: HttpGet) -> tuple[FirstPrint, ...]:
    prints = _first_prints(
        BEA_GDP_PRODUCT_ID, since.year, get, _is_first_gdp_estimate, parse_gdp_release
    )
    return tuple(p for p in prints if p.release_ts <= now)


def fetch_pce(since: date, now: datetime, get: HttpGet) -> tuple[FirstPrint, ...]:
    prints = _first_prints(
        BEA_PERSONAL_INCOME_PRODUCT_ID, since.year, get, _is_outlays_release, parse_pce_release
    )
    return tuple(p for p in prints if p.release_ts <= now)
