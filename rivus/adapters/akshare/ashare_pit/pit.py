"""Point-in-time readers. A value announced on D is usable from the first XSHG session after D.

Session dates are the exchange date strings exactly as the vendor gave them (no tz conversion).
Readers return ``Result`` (value, reason, counts, pit_quality) so a missing value always says why;
the older float/bool-returning methods are thin wrappers over ``.value``.
"""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

from rivus.adapters.akshare.ashare_pit.constant import (
    ALL_KEY,
    R_AFTER_CALENDAR,
    R_BAD_REPORT_DATE,
    R_EMPTY,
    R_LEGACY_SCHEMA,
    R_MISSING_NOTICE,
    R_NO_DELISTED_HISTORY,
    R_NO_FACTOR,
    R_NO_LISTING_ROW,
    R_NO_PRICE,
    R_NO_RECENT_DISTRIBUTION,
    R_NOT_ANNOUNCED,
    R_NOT_LISTED,
    R_SH_UNDATED,
    R_STALE_PRICE,
    STALE_PRICE_SESSIONS,
)
from rivus.adapters.akshare.ashare_pit.sessions import sessions_in_range
from rivus.adapters.akshare.ashare_pit.store import Store
from rivus.adapters.akshare.ashare_pit.visibility import annotate, announced_later, visible_by


@dataclass(frozen=True)
class Result:
    value: Any
    reason: str | None = None
    counts: dict[str, int] = field(default_factory=dict)  # rows not usable, by reason
    pit_quality: str | None = None
    detail: dict[str, float] = field(default_factory=dict)  # e.g. paid / unpaid DPS
    period: str | None = None  # fiscal period the value belongs to


DateLike = date | str
logger = logging.getLogger(__name__)


def _iso(day: DateLike) -> str:
    return day if isinstance(day, str) else day.isoformat()


def _sort_cols(frame: pd.DataFrame, lead: list[str]) -> list[str]:
    return lead + ["_vis"] + (["ingested_at"] if "ingested_at" in frame else [])


def _fiscal_year(
    seen: pd.DataFrame, years: pd.Series, year_num: pd.Series, t: str
) -> tuple[str, bool, bool]:
    """(fiscal year, partial_year, recent) of the dividend yield on ``t``."""
    has_cash = seen["cash_per_10"].fillna(0) > 0
    finals = seen[seen["report_date"].str.endswith("12-31") & has_cash]
    partial = finals.empty
    fy = years[has_cash].max() if partial else finals["report_date"].str[:4].max()
    due = int(t[:4]) - (1 if t[5:7] >= "09" else 2)
    if isinstance(fy, str) and int(fy) < due:
        # N-B2c: no final for the due year, but cash of a later fiscal year was already
        # announced (interim-only payer, or a final implemented late): use that year, partial.
        later = years[has_cash & (year_num >= due)]
        if not later.empty:
            fy, partial = later.max(), True
    if not isinstance(fy, str) or int(fy) < due:
        return (fy if isinstance(fy, str) else years.max()), partial, False
    return fy, partial, True


def _dps_paid_unpaid(
    seen: pd.DataFrame, years: pd.Series, fy: str, bar_date: str | None, t: str
) -> tuple[float, float]:
    """Cash per share of fiscal year ``fy`` already paid / still unpaid on ``t``, bonus-scaled."""
    ratio = seen[["bonus_per_10", "transfer_per_10"]].fillna(0).sum(axis=1)
    bonuses = seen[(ratio > 0) & seen["ex_date"].notna() & (seen["ex_date"] <= bar_date)]
    paid = unpaid = 0.0
    cash = seen["cash_per_10"].fillna(0)
    for _, row in seen[(years == fy) & (cash > 0)].iterrows():
        ex = row["ex_date"]
        per_share = row["cash_per_10"] / 10.0
        if isinstance(ex, str):
            for b_idx, b in bonuses.iterrows():
                if b["ex_date"] >= ex:
                    per_share /= 1.0 + ratio[b_idx] / 10.0
        if isinstance(ex, str) and ex <= t:
            paid += per_share
        else:
            unpaid += per_share
    return paid, unpaid


class PitReader:
    def __init__(self, root: Path) -> None:
        self._store = Store(root)

    def _none_reason(
        self,
        frame: pd.DataFrame,
        annotated: pd.DataFrame,
        counts: Counter[str],
        asof: str,
        symbol: str,
    ) -> str:
        """
        Why no row is usable: nothing stored, announced later, no notice date, or off-calendar.
        """
        if frame.empty:
            return R_NO_DELISTED_HISTORY if self.listing_window(symbol)[1] else R_EMPTY
        if announced_later(annotated, asof):
            return R_NOT_ANNOUNCED
        return R_MISSING_NOTICE if counts[R_MISSING_NOTICE] else R_AFTER_CALENDAR

    def listing_window(self, symbol: str) -> tuple[str | None, str | None]:
        """(min list date over listing + delist tables, max delist date); ``None`` when absent.

        SH's delist table has only a suspension date, which stands in for the delist date.
        """
        listed: list[str] = []
        delisted: list[str] = []
        for dataset in ("listing_sh", "listing_sz", "delist_sh", "delist_sz"):
            table = self._store.read(dataset, ALL_KEY)
            rows = table[table["symbol"] == symbol] if not table.empty else table
            if "list_date" in rows:
                listed += list(rows["list_date"].dropna())
            if "delist_date" in rows:
                delisted += list(rows["delist_date"].dropna())
        return (min(listed) if listed else None, max(delisted) if delisted else None)

    def listed_asof(self, symbol: str, day: DateLike) -> bool:
        """``list_date <= day < delist_date``; a symbol with no listing row fails loudly."""
        list_date, delist_date = self.listing_window(symbol)
        if list_date is None:
            raise LookupError(f"{symbol}: no listing row in the store")
        d = _iso(day)
        return list_date <= d and (delist_date is None or d < delist_date)

    def suspended_sessions(self, symbol: str, start: DateLike, end: DateLike) -> set[str]:
        """XSHG sessions in [start, end] covered by the code's suspension events."""
        events = self._store.read("suspensions", ALL_KEY)
        lo, hi = _iso(start), _iso(end)
        if events.empty:
            return set()
        out: set[str] = set()
        for row in events[events["code"] == symbol.split(".")[0]].itertuples():
            first = max(lo, row.start_date)
            resume = "9999-12-31" if pd.isna(row.expected_resume) else row.expected_resume
            last = hi if pd.isna(row.end_date) else min(hi, row.end_date)
            if first <= last:
                days = sessions_in_range(first, last)
                # the expected-resume session itself trades; it only bounds an event with no
                # end date
                out |= {s for s in days if not pd.isna(row.end_date) or s < resume}
        return out

    def st_result(self, symbol: str, day: DateLike) -> Result:
        """ST from the dated SZ name history. SSE name history is undated, so SH has no ST flag."""
        if symbol.endswith(".SH"):
            return Result(None, R_SH_UNDATED)
        names = self._store.read("names_sz", ALL_KEY)
        if names.empty:
            return Result(None, R_EMPTY)
        rows = names[names["symbol"] == symbol]
        if rows.empty:
            return Result(None, R_EMPTY)
        asof = _iso(day)
        annotated, counts = annotate(rows, "change_date")
        seen = annotated[visible_by(annotated, asof)]
        if seen.empty:
            return Result(None, self._none_reason(rows, annotated, counts, asof, symbol), counts)
        latest = seen.sort_values("change_date").iloc[-1]
        return Result("ST" in str(latest["name"]).upper(), None, counts)

    def is_st_asof(self, symbol: str, day: DateLike) -> bool | None:
        return self.st_result(symbol, day).value

    def _eps_pick(self, symbol: str, day: DateLike, period: str | None) -> Result:
        asof = _iso(day)
        frame = self._numeric("eps", symbol, ["basic_eps"])
        if frame.empty:
            return Result(None, self._none_reason(frame, frame, Counter(), asof, symbol))
        annotated, counts = annotate(
            frame, "notice_date", ("report_date", "notice_date"), "basic_eps"
        )
        seen = annotated[visible_by(annotated, asof)]
        if period is not None:
            seen = seen[seen["report_date"] == period]
        if seen.empty:
            return Result(None, self._none_reason(frame, annotated, counts, asof, symbol), counts)
        row = seen.sort_values(_sort_cols(seen, ["report_date", "notice_date"])).iloc[-1]
        return Result(
            float(row["basic_eps"]),
            None,
            counts,
            row["_quality"],
            period=row["report_date"],
        )

    def eps_result(self, symbol: str, day: DateLike) -> Result:
        """Basic EPS (cumulative YTD, not TTM) of the latest period announced by ``day``."""
        return self._eps_pick(symbol, day, None)

    def eps_period(self, symbol: str, period: str, day: DateLike) -> Result:
        """Basic YTD EPS of one fiscal ``period`` as visible on ``day``."""
        return self._eps_pick(symbol, day, period)

    def eps_asof(self, symbol: str, day: DateLike) -> float | None:
        return self.eps_result(symbol, day).value

    def _numeric(self, dataset: str, symbol: str, cols: list[str]) -> pd.DataFrame:
        """Stored frame with ``cols`` coerced to numbers (older stores hold vendor strings)."""
        frame = self._store.read(dataset, symbol)
        for col in cols:
            if col in frame:
                frame[col] = pd.to_numeric(frame[col], errors="coerce")
        return frame

    def raw_close(self, symbol: str, day: DateLike) -> float | None:
        """Last raw close on or before ``day``; None when that bar is > STALE_PRICE_SESSIONS old."""
        d = _iso(day)
        prices = self._numeric("raw_price", symbol, ["close"])
        prices = prices[prices["date"] <= d] if not prices.empty else prices
        if prices.empty:
            return None
        bar = prices.sort_values("date").iloc[-1]
        lo = (pd.Timestamp(bar["date"]) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        gap = len(sessions_in_range(lo, d)) if lo <= d else 0
        return None if gap > STALE_PRICE_SESSIONS else float(bar["close"])

    def close_before(self, symbol: str, day: DateLike) -> Result:
        """Raw close of the last bar strictly before ``day`` (t-1); stale when >10 sessions old."""
        t = _iso(day)
        prices = self._numeric("raw_price", symbol, ["close"])
        prices = prices[prices["date"] < t] if not prices.empty else prices
        if prices.empty:
            return Result(None, R_NO_PRICE)
        bar = prices.sort_values("date").iloc[-1]
        lo = (pd.Timestamp(bar["date"]) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        hi = (pd.Timestamp(t) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        gap = len(sessions_in_range(lo, hi)) if lo <= hi else 0
        if gap > STALE_PRICE_SESSIONS:
            return Result(None, R_STALE_PRICE)
        return Result(float(bar["close"]), None, period=bar["date"])

    def qfq_series(self, symbol: str) -> pd.DataFrame:
        """date, raw_close, hfq_factor, qfq_close = raw_close *
        factor(as of date) / latest factor.
        Not point-in-time: rebased to the latest factor, so past values move after every corporate
        action.
        """
        prices = self._numeric("raw_price", symbol, ["close"]).sort_values("date")
        factors = self._numeric("hfq_factor", symbol, ["hfq_factor"]).sort_values("date")
        merged = pd.merge_asof(
            prices[["date", "close"]]
            .rename(columns={"close": "raw_close"})
            .assign(_t=lambda f: pd.to_datetime(f["date"])),
            factors[["date", "hfq_factor"]]
            .assign(_t=lambda f: pd.to_datetime(f["date"]))
            .drop(columns="date"),
            on="_t",
            direction="backward",
        ).drop(columns="_t")
        merged["qfq_close"] = (
            merged["raw_close"] * merged["hfq_factor"] / float(factors.iloc[-1]["hfq_factor"])
        )
        return merged

    def adjusted_asof(self, symbol: str, anchor: DateLike) -> pd.DataFrame:
        """Raw closes up to ``anchor`` rebased to the hfq factor known on ``anchor`` (PIT)."""
        a = _iso(anchor)
        factors = self._numeric("hfq_factor", symbol, ["hfq_factor"])
        known = factors[factors["date"] <= a] if not factors.empty else factors
        if known.empty:
            out = pd.DataFrame(columns=["date", "raw_close", "hfq_factor", "adj_close"])
            out.attrs["reason"] = R_NO_FACTOR
            return out
        base = float(known.sort_values("date").iloc[-1]["hfq_factor"])
        series = self.qfq_series(symbol)
        series = series[series["date"] <= a].copy()
        series["adj_close"] = series["raw_close"] * series["hfq_factor"] / base
        return series[["date", "raw_close", "hfq_factor", "adj_close"]]

    def dividend_yield(self, symbol: str, day: DateLike) -> Result:
        """Cash dividend yield on ``day`` from the last complete fiscal year (EM
        RPT_SHAREBONUS_DET).

        Per report period only the rows of its newest snapshot available on ``day`` count (a vendor
        re-key never double counts; see ``visibility``). A malformed report_date is counted
        ``bad_report_date`` and logged, never raised.
        F = latest fiscal year whose FINAL (report_date YYYY-12-31) implementation notice is visible
        on ``day``; DPS = pre-tax cash/10 summed over every visible row of fiscal year F (interims +
        final), so a full-year final is never added to the next year's interim. Before any final
        is visible, the latest fiscal year with visible rows is used (``detail['partial_year']``).
        The ex-date only splits paid from unpaid (``detail``). Each payment is scaled by
        1/prod(1+(送+转)/10) for every bonus/transfer whose ex-date is on/after the payment's and
        on/before the price bar's date (so a bonus ex on ``day`` is not applied to the t-1 close).
        F older than the fiscal year that should be distributed by ``day`` (FY t.year-1 from
        September, else t.year-2): if cash rows of a fiscal year >= that due year are visible
        (interims only, or a late final), that year is used with ``partial_year``; otherwise 0.0
        with reason ``no_recent_distribution``.
        Divided by the raw close of the last session before ``day``. None with a reason when the
        name has no listing row / is not listed, the price is stale, the stored schema is legacy,
        or no dividend row is usable.
        """
        t = _iso(day)
        list_date, _ = self.listing_window(symbol)
        if list_date is None:
            return Result(None, R_NO_LISTING_ROW)
        if not self.listed_asof(symbol, t):
            return Result(None, R_NOT_LISTED)
        price = self.close_before(symbol, t)
        if price.value is None:
            return price
        frame = self._numeric(
            "dividends", symbol, ["cash_per_10", "bonus_per_10", "transfer_per_10"]
        )
        if frame.empty:
            return Result(None, R_EMPTY)
        required = {
            "report_date",
            "notice_date",
            "ex_date",
            "cash_per_10",
            "bonus_per_10",
            "transfer_per_10",
        }
        if not required <= set(frame.columns):
            return Result(None, R_LEGACY_SCHEMA)
        annotated, counts = annotate(
            frame, "notice_date", ("report_date", "notice_date", "ex_date"), "cash_per_10"
        )
        seen = annotated[visible_by(annotated, t)]
        if seen.empty:
            return Result(None, self._none_reason(frame, annotated, counts, t, symbol), counts)
        seen = seen.sort_values(_sort_cols(seen, [])).drop_duplicates(
            ["report_date", "notice_date", "ex_date"], keep="last"
        )
        year_num = pd.to_numeric(seen["report_date"].astype(str).str[:4], errors="coerce")
        bad = seen[year_num.isna()]
        if not bad.empty:  # B8: a malformed report_date is skipped loudly, never raised
            counts[R_BAD_REPORT_DATE] += len(bad)
            logger.warning(
                "ashare_pit_%s symbol=%s rows=%d report_dates=%s",
                R_BAD_REPORT_DATE,
                symbol,
                len(bad),
                list(bad["report_date"]),
            )
            seen, year_num = seen[year_num.notna()], year_num[year_num.notna()]
            if seen.empty:
                return Result(None, R_BAD_REPORT_DATE, counts)
        years = year_num.astype(int).astype(str)
        fy, partial, recent = _fiscal_year(seen, years, year_num, t)
        if not recent:
            return Result(0.0, R_NO_RECENT_DISTRIBUTION, counts, period=f"{fy}-12-31")
        paid, unpaid = _dps_paid_unpaid(seen, years, fy, price.period, t)
        return Result(
            (paid + unpaid) / price.value,
            None,
            counts,
            detail={"dps_paid": paid, "dps_unpaid": unpaid, "partial_year": float(partial)},
            period=f"{fy}-12-31",
        )
