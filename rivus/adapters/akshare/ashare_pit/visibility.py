"""Per-row announcement visibility: the first XSHG session a row may be used, with vintages.

A row announced on D is visible from the first session after D. Rows that cannot be placed are
counted by reason (``missing_notice``, ``announce_after_calendar``), never dropped silently and
never raised for the whole frame.

Vintages (``value_col`` given). The store keeps, per report period (``key_cols[0]``), one full
snapshot of the vendor's rows per ingest in which that period changed (an identical re-ingest
only moves ``last_seen``). Ingest stamps (UTC) are placed on the Shanghai calendar
(``ingest_known_date``) before any comparison with China-dated vendor fields.

- A row of a later snapshot equal to a row of the period's previous snapshot (same key, same
  value) keeps that row's visibility and label.
- Any other row (changed value, re-keyed notice/ex-date, a new sibling, a value flipping back)
  is a restatement known from ``ref``: its vendor ``update_date`` when that is later than the
  previous snapshot's last observation, else this ingest; always capped at this ingest.
- Snapshot start (N1): a later snapshot becomes the period's current one from the LATEST ``ref``
  over its changed rows, so it is current only once every change in it is known. It starts at
  its ingest instead when a previous row vanished, a matched row changed a non-value fact (e.g.
  bonus ratio), a changed row has no usable notice, or no row changed.
- ``visible_by(asof)`` reads, per period, only the newest snapshot current on ``asof`` (the
  first snapshot always), so a later ingest can never change a past as-of answer and rows of two
  snapshots are never combined.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import pandas as pd

from rivus.adapters.akshare.ashare_pit.constant import (
    PQ_AS_ANNOUNCED,
    PQ_FIRST_NOTICE,
    PQ_RESTATED,
    R_AFTER_CALENDAR,
    R_MISSING_NOTICE,
)
from rivus.adapters.akshare.ashare_pit.sessions import available_from, last_session


@dataclass(frozen=True)
class PriorMatch:
    observed: str  # the previous snapshot's last observation
    old: tuple | None  # (value, vis, label, facts) of the row with the same key, if any
    unchanged: bool  # the same key with the same value


def _same(a: object, b: object) -> bool:
    return (pd.isna(a) and pd.isna(b)) or a == b


_SHANGHAI = "Asia/Shanghai"
_OPEN = "09:30"  # XSHG/XSHE continuous auction open (CST)
# Columns that are provenance / internal, not vendor facts, when comparing a row across snapshots.
_NOT_FACTS = frozenset({"source", "license", "ingested_at", "last_seen", "pit_quality"})


def ingest_known_date(stamp: object) -> str:
    """The Shanghai calendar date an ingest is "known" on for next-session visibility.

    Ingest stamps are UTC, vendor dates are China dates; a stamp before the 09:30 Shanghai open
    counts as known the previous day.
    """
    text = str(stamp or "")
    if len(text) <= 10:
        return text
    ts = pd.Timestamp(text)
    ts = (ts.tz_localize("UTC") if ts.tzinfo is None else ts).tz_convert(_SHANGHAI)
    day = ts.normalize() - pd.Timedelta(days=1) if ts.strftime("%H:%M") < _OPEN else ts.normalize()
    return day.strftime("%Y-%m-%d")


def _observed(row: pd.Series, ingested: str) -> str:
    last_seen = row.get("last_seen")
    return max(ingested, ingest_known_date(last_seen)) if isinstance(last_seen, str) else ingested


def _facts(row: pd.Series, value_col: str | None) -> tuple:
    """
    A row's vendor facts other than the value column (bonus ratio, plan dates, update_date...).
    """
    return tuple(
        (c, None if pd.isna(row[c]) else row[c])
        for c in row.index
        if c not in _NOT_FACTS and c != value_col and not str(c).startswith("_")
    )


def _period_of(row: pd.Series, key_cols: tuple[str, ...]) -> object:
    period = row[key_cols[0]] if key_cols else None
    return "" if pd.isna(period) else period


def _previous_snapshot(
    previous: dict[object, tuple[str, dict, str]],
    building: dict[object, tuple[str, dict, str]],
    period: object,
    vintage: str,
    value_col: str | None,
) -> tuple[str, dict, str] | None:
    """The period's previous snapshot; a snapshot of an earlier vintage is closed on the way."""
    if value_col is None:
        return None
    if period in building and building[period][0] != vintage:
        previous[period] = building.pop(period)
    return previous.get(period)


def _unplaceable(notice: object, last: str) -> str | None:
    """The reason a row cannot be placed on the calendar, else None."""
    if not isinstance(notice, str):
        return R_MISSING_NOTICE
    if notice >= last:  # no next session exists in the calendar
        return R_AFTER_CALENDAR
    return None


def _start_meta(
    meta: dict[tuple[object, str], dict],
    prev: tuple[str, dict, str] | None,
    period: object,
    vintage: str,
    ingested: str,
) -> dict | None:
    """The start bookkeeping (N1) of a later snapshot of ``period``; None for the first one."""
    if prev is None or not ingested:
        return None
    return meta.setdefault(
        (period, vintage),
        {"prev_keys": set(prev[1]), "keys": set(), "refs": [], "force": False, "at": ingested},
    )


def _prior_match(
    prev: tuple[str, dict, str] | None, key: tuple, row: pd.Series, value_col: str | None
) -> PriorMatch | None:
    if prev is None:
        return None
    old = prev[1].get(key)
    return PriorMatch(prev[2], old, old is not None and _same(old[0], row[value_col]))


def _forces_start(
    prior: PriorMatch | None, reason: str | None, row: pd.Series, value_col: str | None
) -> bool:
    """Whether a row makes its snapshot start at its ingest (N1): a changed non-value fact, or a
    changed row with no usable notice."""
    if prior is None:
        return False
    if prior.old is not None and prior.unchanged:
        return prior.old[3] != _facts(row, value_col)
    return reason is not None


def _note_row(info: dict | None, key: tuple, force: bool) -> None:
    if info is None:
        return
    info["keys"].add(key)
    if force:
        info["force"] = True


def _vintaged(
    update: object, notice: str, prior: PriorMatch | None, ingested: str, last: str
) -> tuple[str | None, str | None, str | None]:
    """(visible, label, ref) of a placed row of a vintaged frame; ``ref`` only when restated."""
    visible = available_from(notice)
    if prior is None:
        first = isinstance(update, str) and update > notice
        return visible, PQ_FIRST_NOTICE if first else PQ_AS_ANNOUNCED, None
    if prior.old is not None and prior.unchanged:
        return prior.old[1], prior.old[2], None  # unchanged since the previous snapshot
    # Known no earlier than the previous snapshot's last observation, and no later than this
    # ingest; a vendor update_date in between dates the change.
    floor = min(prior.observed, ingested) if ingested else prior.observed
    ref = update if isinstance(update, str) and update > floor else ingested
    ref = min(ref, ingested) if ingested else ref
    if ref >= last:
        return None, None, ref
    return max(visible, available_from(ref)), PQ_RESTATED, ref


def _snapshot_starts(
    meta: dict[tuple[object, str], dict], last: str
) -> dict[tuple[object, str], str]:
    """
    N1: a later snapshot becomes current once ALL its changes are known: the latest ref over its
    changed rows; its ingest date if a previous row vanished, a non-value fact changed, a
    changed row has no usable notice, or nothing changed (e.g. a removal only).
    """
    starts: dict[tuple[object, str], str] = {}
    for ident, info in meta.items():
        removed = bool(info["prev_keys"] - info["keys"])
        start = info["at"] if info["force"] or removed or not info["refs"] else max(info["refs"])
        starts[ident] = available_from(start) if start < last else "9999-12-31"
    return starts


def annotate(
    frame: pd.DataFrame,
    announce_col: str,
    key_cols: tuple[str, ...] = (),
    value_col: str | None = None,
) -> tuple[pd.DataFrame, Counter[str]]:
    """
    ``frame`` plus ``_vis`` / ``_quality`` (and ``_period`` / ``_vintage`` / ``_vintage_from``).
    """
    counts: Counter[str] = Counter()
    out = frame.copy()
    if "ingested_at" in out:
        out = out.sort_values("ingested_at", kind="stable")
    last = last_session()
    vis: list[str | None] = []
    quality: list[str | None] = []
    periods: list[object] = []
    vintages: list[str] = []
    # period -> (vintage id, {key: (value, vis, label, facts)}, last observation) of a snapshot
    previous: dict[object, tuple[str, dict, str]] = {}
    building: dict[object, tuple[str, dict, str]] = {}
    # (period, vintage) of a later snapshot -> start bookkeeping (N1)
    meta: dict[tuple[object, str], dict] = {}

    for _, row in out.iterrows():
        vintage = str(row.get("ingested_at") or "")
        ingested = ingest_known_date(vintage)
        period = _period_of(row, key_cols)
        prev = _previous_snapshot(previous, building, period, vintage, value_col)
        periods.append(period)
        vintages.append(vintage)
        notice = row[announce_col]
        key = tuple(row[c] for c in key_cols) if value_col is not None else ()
        prior = _prior_match(prev, key, row, value_col)
        reason = _unplaceable(notice, last)
        info = _start_meta(meta, prev, period, vintage, ingested)
        _note_row(info, key, _forces_start(prior, reason, row, value_col))
        visible: str | None = None
        label: str | None = None
        if reason is not None:
            counts[reason] += 1
        elif value_col is None:
            visible = available_from(notice)
        else:
            visible, label, ref = _vintaged(row.get("update_date"), notice, prior, ingested, last)
            if ref is not None:
                if info is not None:
                    info["refs"].append(ref)
                if visible is None:
                    counts[R_AFTER_CALENDAR] += 1
        if value_col is not None:
            snap = building.setdefault(period, (vintage, {}, ingested))
            snap[1][key] = (row[value_col], visible, label, _facts(row, value_col))
            building[period] = (vintage, snap[1], max(snap[2], _observed(row, ingested)))
        vis.append(visible)
        quality.append(label)

    starts = _snapshot_starts(meta, last)
    vintage_from = [starts.get(ident) for ident in zip(periods, vintages, strict=True)]
    if value_col is None:  # not vintaged: every row belongs to the one stored snapshot
        vintages = [""] * len(vintages)
    columns: dict[str, list] = {
        "_vis": vis,
        "_quality": quality,
        "_period": periods,
        "_vintage": vintages,
        "_vintage_from": vintage_from,
    }
    for name, values in columns.items():
        out[name] = pd.Series(values, index=out.index, dtype=object)
    return out, counts


def current_snapshot(annotated: pd.DataFrame, asof: str) -> pd.Series:
    """Per period, True for rows of the newest snapshot whose ingest is available on ``asof``."""
    usable = annotated["_vintage_from"].map(lambda v: v is None or v <= asof).astype(bool)
    # "" for not-yet-usable rows keeps the column all-str (pandas 2.3 cannot max str + NaN);
    # vintages are non-empty ISO stamps, so "" never wins.
    newest = annotated["_vintage"].where(usable, "").groupby(annotated["_period"]).transform("max")
    return (annotated["_vintage"] == newest) & usable


def visible_by(annotated: pd.DataFrame, asof: str) -> pd.Series:
    shown = annotated["_vis"].map(lambda v: isinstance(v, str) and v <= asof).astype(bool)
    return shown & current_snapshot(annotated, asof)


def announced_later(annotated: pd.DataFrame, asof: str) -> bool:
    return bool(annotated["_vis"].map(lambda v: isinstance(v, str) and v > asof).any())
