"""Where ``rivus-judge`` gets real bars: Binance.US or your own file."""

from __future__ import annotations

import csv
import hashlib
import math
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Final, TypeVar

import requests

from rivus.adapters.binance.client import BinanceClient
from rivus.core.backtesting.decision_judge import (
    BAR_INTERVALS,
    JudgeError,
    JudgeErrorCode,
    Prices,
    check_bars,
)
from rivus.core.market_data.client import Bar
from rivus.core.market_data.fetch.errors import VenueHTTPError, VenueRateLimitError
from rivus.core.market_data.trading_calendar import (
    MarketCalendar,
    calendar_through,
    resolve_market_calendar,
)

BINANCE_US_URL: Final[str] = "https://api.binance.us"
BINANCE_SOURCE: Final[str] = "Binance.US public spot bars"
FILE_CAVEAT: Final[str] = "PRICES CAME FROM YOUR FILE. NOTHING VERIFIES THEM."
DIVIDEND_CAVEAT: Final[str] = (
    "Unless your prices are already adjusted for dividends, dividends are not counted: this lowers "
    "buy-and-hold more than an agent that is often out of the market, and a short pays none."
)
OPEN_TIME_NOTE: Final[str] = "Times in your price file were read as the time each bar opens."
_VALUES: Final[tuple[str, ...]] = ("open", "high", "low", "close", "volume")
_IGNORED_COLUMN: Final[str] = "Adj Close"
_PLAIN_DATE: Final[re.Pattern[str]] = re.compile(r"\d{4}-\d{2}-\d{2}")
# An overnight move this large, either way, is asked about.
_SPLIT_JUMP: Final[float] = 1.45
_EPOCH: Final[datetime] = datetime(1970, 1, 1, tzinfo=timezone.utc)
_HTTP_BANNED: Final[int] = 418
# Bars, the instant each one really opens and closes, and the gaps between them.
_Window = tuple[tuple[Bar, ...], tuple[datetime, ...], tuple[datetime, ...], tuple[str, ...]]


@dataclass(frozen=True)
class PriceOptions:
    bars_file: Path | None = None
    allow_gaps: bool = False


@dataclass(frozen=True)
class ShippedPriceSpec:
    path: Path
    instrument_id: str
    source: str
    chart_source: str


def load_prices(
    instrument_id: str,
    first_instant: datetime,
    until: datetime | None,
    bar: str,
    options: PriceOptions,
) -> Prices:
    """Closed, gap-free bars from the last one before ``first_instant`` can fill, to ``until``."""
    stock = _calendar(instrument_id) is MarketCalendar.XNYS
    if stock and bar != "1d":
        raise JudgeError(JudgeErrorCode.USAGE, "stocks are scored on daily bars", "drop --bar")
    if options.bars_file is not None:
        return _file_prices(instrument_id, first_instant, until, bar, options)
    end = until or datetime.now(timezone.utc)
    if instrument_id.startswith("binance_spot:"):
        fetched = _binance(instrument_id, first_instant, end, bar)
        window = _continuous(fetched, bar, first_instant, end, options.allow_gaps)
        return Prices(*window, BINANCE_SOURCE, (), None, f"Real prices: {BINANCE_SOURCE}", ())
    raise JudgeError(
        JudgeErrorCode.UNSUPPORTED_INSTRUMENT,
        f"no price source for {instrument_id!r}",
        "use binance_spot:<SYMBOL>, or us_equity:<SYMBOL> with --bars FILE",
    )


def load_shipped_prices(
    spec: ShippedPriceSpec,
    first_instant: datetime,
    until: datetime,
) -> Prices:
    """Daily crypto bars copied from an exchange into this package, scored as real prices."""
    rows, digest = _read_csv(spec.path, spec.instrument_id, daily_session=False)
    window = _continuous(rows, "1d", first_instant, until, False)
    return Prices(
        *window,
        f"{spec.source} (sha256 {digest})",
        (),
        digest,
        f"Real prices: {spec.chart_source}",
        (),
    )


def _file_prices(
    instrument_id: str,
    first_instant: datetime,
    until: datetime | None,
    bar: str,
    options: PriceOptions,
) -> Prices:
    path = options.bars_file
    if path is None:
        raise AssertionError("only called with a price file")
    venue = instrument_id.partition(":")[0]
    if venue not in ("binance_spot", "us_equity"):
        raise JudgeError(
            JudgeErrorCode.UNSUPPORTED_INSTRUMENT,
            f"a price file cannot score {instrument_id!r}: only spot crypto and US stocks "
            "(funding and contract terms are not modelled)",
            "use binance_spot:<SYMBOL> or us_equity:<SYMBOL>",
        )
    stock = venue == "us_equity"
    rows, digest = _read_csv(path, instrument_id, daily_session=stock)
    source = f"your file {path.name} (sha256 {digest}), taken as given"
    caveats = [FILE_CAVEAT]
    warnings: list[str] = []
    if stock:
        source += "; it must already be split-adjusted, and dividends are not added"
        caveats.append(DIVIDEND_CAVEAT)
        warnings.append("Dividends are not added to the returns.")
        _check_daily_rows(path, rows)
        window = _sessions(rows, first_instant, until, options.allow_gaps)
        splits = _split_warnings(window[0])
        caveats.extend(splits)
        warnings.extend(
            f"{split.partition(':')[0]}: possible unadjusted split, or a real move?"
            for split in splits
        )
    else:
        caveats.append(OPEN_TIME_NOTE)
        _check_row_spacing(path, rows, bar)
        window = _continuous(rows, bar, first_instant, until, options.allow_gaps)
    if until is None and window[0] and _stops_early(window[2][-1], stock, bar):
        stopped = (
            f"The price file stops on {rows[-1].timestamp:%Y-%m-%d}. Nothing after that is scored."
        )
        caveats.append(stopped)
        warnings.append(stopped)
    return Prices(
        *window,
        source,
        tuple(caveats),
        digest,
        "Prices: your file, not verified",
        tuple(warnings),
    )


def _stops_early(last_close: datetime, stock: bool, bar: str) -> bool:
    """Whether a later bar has already closed that the file does not have."""
    now = datetime.now(timezone.utc)
    if not stock:
        return last_close + BAR_INTERVALS[bar] <= now
    calendar = calendar_through(MarketCalendar.XNYS, now)
    later = (
        calendar.sessions_in_range(
            (last_close + timedelta(days=1)).date().isoformat(), now.date().isoformat()
        )
        if last_close.date() < now.date()
        else []
    )
    return any(calendar.session_close(day) <= now for day in later)


def _check_daily_rows(path: Path, rows: Sequence[Bar]) -> None:
    """Weekly or monthly rows are refused, not scored as daily bars with gaps."""
    if len(rows) < 2:
        return
    calendar = calendar_through(MarketCalendar.XNYS, datetime.now(timezone.utc))
    closest = _usual(
        [
            len(calendar.sessions_in_range(a.timestamp.date(), b.timestamp.date())) - 1
            for a, b in zip(rows, rows[1:], strict=False)
        ]
    )
    if closest > 1:
        raise _refuse_file(
            path,
            f"its rows are mostly {closest} trading days apart; stocks need one row per day",
        )


def _split_warnings(bars: Sequence[Bar]) -> list[str]:
    """The three largest overnight jumps that look like a split, in date order."""
    jumps = [
        (max(after.open / before.close, before.close / after.open), before, after)
        for before, after in zip(bars, bars[1:], strict=False)
    ]
    largest = sorted((j for j in jumps if j[0] >= _SPLIT_JUMP), key=lambda j: j[0], reverse=True)
    return [
        f"CHECK {after.timestamp:%Y-%m-%d}: opens at {after.open:g} after a close of "
        f"{before.close:g}: an unadjusted split, or a real move?"
        for _, before, after in sorted(largest[:3], key=lambda j: j[2].timestamp)
    ]


_Spacing = TypeVar("_Spacing", int, timedelta)


def _usual(spacings: Sequence[_Spacing]) -> _Spacing:
    """The most common spacing, the smallest on a tie: one stray row does not change it."""
    counts = Counter(spacings)
    return min(counts, key=lambda spacing: (-counts[spacing], spacing))


def _spacing_name(spacing: timedelta) -> str:
    minutes = int(spacing.total_seconds() // 60)
    for size, unit in ((1440, "d"), (60, "h")):
        if minutes % size == 0:
            return f"{minutes // size}{unit}"
    return f"{minutes}m"


def _check_row_spacing(path: Path, rows: Sequence[Bar], bar: str) -> None:
    """A file of another interval is named as such, never read as one full of gaps."""
    if len(rows) < 2:
        return
    closest = _usual([b.timestamp - a.timestamp for a, b in zip(rows, rows[1:], strict=False)])
    known = closest in BAR_INTERVALS.values()
    if closest > BAR_INTERVALS[bar] or (known and closest != BAR_INTERVALS[bar]):
        found = _spacing_name(closest)
        raise JudgeError(
            JudgeErrorCode.BAD_BARS_FILE,
            f"{path.name} has {found} rows, not {bar}; this command reads "
            f"{', '.join(BAR_INTERVALS)}",
            f"pass --bar {found}" if known else f"use a file of {bar} rows",
        )
    step = BAR_INTERVALS[bar]
    for row in rows:
        if (row.timestamp - _EPOCH) % step:
            where = "00:00 UTC" if bar == "1d" else f"a whole {bar} step from 00:00 UTC"
            raise _refuse_file(
                path,
                f"{bar} bars must open at {where}; the first that does not is "
                f"{row.timestamp.isoformat()}",
            )


def _calendar(instrument_id: str) -> MarketCalendar:
    if not instrument_id.partition(":")[2]:
        raise JudgeError(
            JudgeErrorCode.UNSUPPORTED_INSTRUMENT,
            f"instrument {instrument_id!r} has no symbol",
            "use binance_spot:<SYMBOL> for crypto or us_equity:<SYMBOL> for a US stock",
        )
    try:
        calendar = resolve_market_calendar(instrument_id)
    except ValueError as exc:
        raise JudgeError(
            JudgeErrorCode.UNSUPPORTED_INSTRUMENT,
            f"unknown instrument {instrument_id!r}",
            "use binance_spot:<SYMBOL> for crypto or us_equity:<SYMBOL> for a US stock",
        ) from exc
    if calendar is MarketCalendar.XSHG:
        raise JudgeError(
            JudgeErrorCode.UNSUPPORTED_INSTRUMENT,
            f"{instrument_id!r} trades in China, which this command does not score",
            "use a crypto pair or a US stock",
        )
    return calendar


def _continuous(
    rows: Sequence[Bar],
    bar: str,
    first_instant: datetime,
    until: datetime | None,
    allow_gaps: bool,
) -> _Window:
    """A 24/7 market: a bar closes one interval after it opens, with none missing."""
    step = BAR_INTERVALS[bar]
    if until is None:
        until = min(datetime.now(timezone.utc), rows[-1].timestamp + step)
    first_close = _EPOCH + -((_EPOCH - first_instant) // step) * step  # ceiling
    last_close = _EPOCH + ((until - _EPOCH) // step) * step
    if last_close < first_close + step:
        return (), (), (), ()
    bars = tuple(b for b in rows if first_close <= b.timestamp + step <= last_close)
    gaps = check_bars(bars, bar, first_close, last_close, allow_gaps)
    opens = tuple(b.timestamp for b in bars)
    return bars, opens, tuple(at + step for at in opens), gaps


def _sessions(
    rows: Sequence[Bar], first_instant: datetime, until: datetime | None, allow_gaps: bool
) -> _Window:
    """US stock days: one bar per NYSE session, with that session's real open and close."""
    by_day = {b.timestamp.date(): b for b in rows}
    now = datetime.now(timezone.utc)
    calendar = calendar_through(MarketCalendar.XNYS, now)
    end = min(now, until) if until is not None else now
    days = calendar.sessions_in_range(
        (first_instant - timedelta(days=15)).date().isoformat(), end.date().isoformat()
    )
    closed = [d for d in days if calendar.session_close(d) <= end]
    if until is None and rows:
        closed = [d for d in closed if d.date() <= rows[-1].timestamp.date()]
    opens = [calendar.session_open(d).to_pydatetime() for d in closed]
    # The first bar is the last session before the one the first decision can fill in.
    start = next((i for i, at in enumerate(opens) if at >= first_instant), len(opens)) - 1
    if start < 0:
        return (), (), (), ()
    days = closed[start:]
    missing = [i for i, d in enumerate(days) if d.date() not in by_day]
    gaps = _session_gaps([d.date() for d in days], missing)
    if missing and not allow_gaps:
        raise JudgeError(
            JudgeErrorCode.MISSING_BARS,
            f"{gaps[0]}; nothing was filled in",
            "add the missing rows, pass --allow-gaps to score across them, or pass an earlier "
            "--until",
        )
    wanted = [(d, at) for d, at in zip(days, opens[start:], strict=True) if d.date() in by_day]
    return (
        tuple(by_day[d.date()] for d, _ in wanted),
        tuple(at for _, at in wanted),
        tuple(calendar.session_close(d).to_pydatetime() for d, _ in wanted),
        gaps,
    )


def _session_gaps(days: Sequence[date], missing: Sequence[int]) -> tuple[str, ...]:
    """One line for each run of consecutive missing sessions."""
    runs: list[list[int]] = []
    for index in missing:
        if runs and runs[-1][-1] == index - 1:
            runs[-1].append(index)
        else:
            runs.append([index])
    return tuple(
        f"no bar for the NYSE session of {days[run[0]]}"
        if len(run) == 1
        else f"no bars for {len(run)} NYSE sessions from {days[run[0]]} to {days[run[-1]]}"
        for run in runs
    )


def _refuse_file(path: Path, problem: str) -> JudgeError:
    return JudgeError(
        JudgeErrorCode.BAD_BARS_FILE,
        f"{path.name}: {problem}",
        "see the price file format in rivus-judge --help",
    )


def _columns(path: Path, header: list[str], *, stock: bool) -> list[int]:
    """Where time, open, high, low, close and volume sit; anything unexpected is named."""
    named = [name.strip() for name in header]
    keep = [i for i, name in enumerate(named) if name != _IGNORED_COLUMN]
    lowered = [named[i].lower() for i in keep]
    first = ("date", "time") if stock else ("open_time",)
    if not stock and lowered[:1] in (["time"], ["date"]):
        raise _refuse_file(
            path,
            f"rename the first column {named[0]!r} to open_time, if it holds the time each bar "
            "opens: times stamped at the close would let a decision fill at an earlier price",
        )
    if len(lowered) == 1 + len(_VALUES) and lowered[0] in first and tuple(lowered[1:]) == _VALUES:
        return keep
    wanted = f"{'Date' if stock else 'open_time'},Open,High,Low,Close,Volume"
    raise _refuse_file(
        path,
        f"the first line is {','.join(named)[:120]!r}; rename or reorder the columns to exactly "
        f"{wanted} and remove the others",
    )


def _number(path: Path, number: int, raw: str) -> float:
    value = raw.strip()
    for sign, fix in (
        ("$", "remove the dollar signs"),
        (",", "write numbers with a point and no thousands separators, as 1230.09"),
    ):
        if sign in value:
            raise _refuse_file(path, f"line {number} has {value!r}: {fix}")
    try:
        parsed = float(value)
    except ValueError as exc:
        raise _refuse_file(
            path,
            f"line {number} has {value!r} where a number belongs: fill it in or remove this row",
        ) from exc
    if not math.isfinite(parsed):
        raise _refuse_file(path, f"line {number}: every number must be finite")
    return parsed


def _stamp(path: Path, number: int, raw: str, *, stock: bool) -> datetime:
    """A bar's time: for a stock the session date, for crypto the instant it opens."""
    value = raw.strip()
    opens = f"line {number} has {raw!r}: write the time each bar opens with its zone, as "
    opens += "2026-12-01T00:00:00Z"
    if stock and _PLAIN_DATE.fullmatch(value):
        value += "T00:00:00+00:00"
    try:
        stamp = datetime.fromisoformat(value)
    except ValueError as exc:
        problem = f"line {number} has the date {raw!r}: write dates as 2026-12-01"
        raise _refuse_file(path, problem if stock else opens) from exc
    if stamp.tzinfo is None:
        problem = f"line {number} has the time {raw!r} with no zone: write the date alone, as "
        raise _refuse_file(path, problem + "2026-12-01" if stock else opens)
    if not stock:
        return stamp.astimezone(timezone.utc)
    day = datetime(stamp.year, stamp.month, stamp.day, tzinfo=timezone.utc)
    if stamp.time() != datetime.min.time() and not _inside_session(stamp):
        raise _refuse_file(
            path,
            f"line {number} has the time {raw!r}, which is not inside that day's session: write "
            "the session date alone, as 2026-12-01",
        )
    return day


def _inside_session(stamp: datetime) -> bool:
    calendar = calendar_through(MarketCalendar.XNYS, datetime.now(timezone.utc))
    day = stamp.date().isoformat()
    if not calendar.first_session.date() <= stamp.date() <= calendar.last_session.date():
        return False
    return calendar.is_session(day) and (
        calendar.session_open(day) <= stamp <= calendar.session_close(day)
    )


def _read_csv(
    path: Path, instrument_id: str, *, daily_session: bool
) -> tuple[tuple[Bar, ...], str]:
    """Validated rows in file order, and the file's SHA-256. Nothing is repaired or sorted."""
    try:
        raw = path.read_bytes()
        lines = csv.reader(raw.decode("utf-8-sig").splitlines())
        table = [(number, fields) for number, fields in enumerate(lines, start=1)]
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        raise _refuse_file(path, f"cannot read it: {str(exc)[:200]}") from exc
    table = [(number, fields) for number, fields in table if any(f.strip() for f in fields)]
    if not table:
        raise _refuse_file(path, "it is empty")
    keep = _columns(path, table[0][1], stock=daily_session)
    width = len(table[0][1])
    calendar = calendar_through(MarketCalendar.XNYS, datetime.now(timezone.utc))
    rows: list[Bar] = []
    previous: datetime | None = None
    for number, fields in table[1:]:
        if len(fields) != width:
            raise _refuse_file(
                path,
                f"line {number} has {len(fields)} fields, not {width}: remove the row or the "
                "extra commas",
            )
        stamp = _stamp(path, number, fields[keep[0]], stock=daily_session)
        opened, high, low, close, volume = (_number(path, number, fields[i]) for i in keep[1:])
        if not (0 < low <= min(opened, close) and max(opened, close) <= high and volume >= 0):
            raise _refuse_file(
                path, f"line {number}: impossible prices (need 0 < low <= open, close <= high)"
            )
        if previous is not None and stamp <= previous:
            if daily_session and stamp == previous:
                raise _refuse_file(
                    path,
                    f"line {number}: stocks need one row for the whole session; this file has "
                    f"several for {stamp.date()}: use daily bars",
                )
            fix = "remove the repeated row" if stamp == previous else "sort the rows oldest first"
            raise _refuse_file(path, f"line {number} is not later than the line above: {fix}")
        previous = stamp
        if daily_session:
            # Sessions outside the calendar cannot be scored, so those rows are left out.
            if not calendar.first_session.date() <= stamp.date() <= calendar.last_session.date():
                continue
            if not calendar.is_session(stamp.date().isoformat()):
                raise _refuse_file(
                    path, f"line {number}: {stamp.date()} is not an NYSE session: remove this row"
                )
        rows.append(Bar(instrument_id, stamp, opened, high, low, close, volume))
    if not rows:
        raise _refuse_file(path, "it has no price rows that can be scored")
    return tuple(rows), hashlib.sha256(raw).hexdigest()


def _fetch_failed(source: str, instrument_id: str, exc: Exception) -> JudgeError:
    # 418 is Binance's temporary ban for a caller that kept going after a 429.
    banned = isinstance(exc, VenueHTTPError) and exc.http_status == _HTTP_BANNED
    if banned or isinstance(exc, VenueRateLimitError):
        return JudgeError(
            JudgeErrorCode.PRICE_FETCH_FAILED,
            f"{source} is rate limiting this network",
            "wait a few minutes and run again",
        )
    return JudgeError(
        JudgeErrorCode.PRICE_FETCH_FAILED,
        f"could not load {instrument_id} from {source}: {str(exc)[:200]}",
        "check the symbol and your network, then run again",
    )


def _binance(instrument_id: str, first_instant: datetime, until: datetime, bar: str) -> list[Bar]:
    step = BAR_INTERVALS[bar]
    if until <= first_instant:
        return []
    try:
        # The connector keeps bars closing in [start, end); the caller drops any after until.
        return BinanceClient(rest_base_url=BINANCE_US_URL).get_historical_bars(
            instrument_id, first_instant - step, until + step / 2, bar
        )
    except (requests.RequestException, OSError, RuntimeError, ValueError) as exc:
        raise _fetch_failed(BINANCE_SOURCE, instrument_id, exc) from exc
