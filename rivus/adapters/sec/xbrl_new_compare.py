"""How the next method's series differ from the ones in use, for whoever decides the switch."""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from datetime import date, datetime

from rivus.adapters.sec.constant import XBRL_NEW_SERIES
from rivus.adapters.sec.xbrl_new_build import new_series_store, read_company_state, stored_names
from rivus.core.market_data.catalog.canonical import canonical_field_instrument_id
from rivus.core.market_data.catalog.field_store import FieldCatalogStore
from rivus.core.market_data.fields.field.store import FieldStore
from rivus.core.market_data.fields.field.types import FieldObservation
from rivus.core.market_data.fields.ingestion.field.writer import read_full_series


@dataclass(frozen=True)
class XbrlDifference:
    """One company's field where the two methods disagree, with the values."""

    field_name: str
    instrument_id: str
    changed: list[tuple[str, float, float]]
    dropped: list[tuple[str, float]]
    added: list[tuple[str, float]]


@dataclass(frozen=True)
class XbrlMissing:
    """An old series with values whose new one has none."""

    field_name: str
    instrument_id: str
    reason: str


@dataclass(frozen=True)
class XbrlRankShift:
    """Companies whose cross-sectional rank of the latest value (1 = highest) moves too far."""

    field_name: str
    companies: int
    moves: list[tuple[str, int, int]]


@dataclass(frozen=True)
class XbrlComparison:
    differences: list[XbrlDifference]
    missing: list[XbrlMissing]
    ranks: list[XbrlRankShift]


@dataclass(frozen=True)
class CompareOptions:
    """Ranks use each company's last value by ``as_of`` and list moves over ``rank_limit``."""

    as_of: date
    rank_limit: int
    instruments: Collection[str] = ()


def _dated(observations: list[FieldObservation]) -> dict[datetime, float]:
    return {o.timestamp: o.value for o in observations}


def _ranks(values: Mapping[str, float]) -> dict[str, int]:
    ordered = sorted(values, key=lambda name: (-values[name], name))
    return {name: place for place, name in enumerate(ordered, start=1)}


def _rank_shift(
    field_name: str, latest: Mapping[str, tuple[float, float]], limit: int
) -> XbrlRankShift:
    old = _ranks({name: pair[0] for name, pair in latest.items()})
    new = _ranks({name: pair[1] for name, pair in latest.items()})
    moved = sorted(
        (name for name in latest if abs(old[name] - new[name]) > limit),
        key=lambda name: (-abs(old[name] - new[name]), name),
    )
    return XbrlRankShift(field_name, len(latest), [(n, old[n], new[n]) for n in moved])


def compare_new_series(
    store: FieldStore, catalog: FieldCatalogStore, options: CompareOptions
) -> XbrlComparison:
    """Every old series against its new one."""
    old_store = store.with_literal_storage_names()
    new_store = new_series_store(store)
    differences: list[XbrlDifference] = []
    missing: list[XbrlMissing] = []
    ranks: list[XbrlRankShift] = []
    names = stored_names(catalog, options.instruments)
    for field_name, series in XBRL_NEW_SERIES.items():
        latest: dict[str, tuple[float, float]] = {}
        for name in names:
            old = _dated(read_full_series(old_store, name, field_name))
            new = _dated(read_full_series(new_store, name, series))
            if old and not new:
                state = read_company_state(store, name)
                reasons = {} if state is None else state.reasons
                reason = reasons[field_name] if field_name in reasons else "not built"
                missing.append(XbrlMissing(field_name, name, reason))
                continue
            difference = XbrlDifference(
                field_name,
                name,
                [
                    (t.date().isoformat(), old[t], new[t])
                    for t in sorted(old.keys() & new.keys())
                    if not math.isclose(old[t], new[t])
                ],
                [(t.date().isoformat(), old[t]) for t in sorted(old.keys() - new.keys())],
                [(t.date().isoformat(), new[t]) for t in sorted(new.keys() - old.keys())],
            )
            if difference.changed or difference.dropped or difference.added:
                differences.append(difference)
            known = [[v for t, v in s.items() if t.date() <= options.as_of] for s in (old, new)]
            if all(known):
                latest[name] = (known[0][-1], known[1][-1])
        ranks.append(_rank_shift(field_name, latest, options.rank_limit))
    return XbrlComparison(differences, missing, ranks)


def unexplained(comparison: XbrlComparison, explanations: str) -> list[tuple[str, str]]:
    """``(ticker, field)`` pairs with a missing series or a dropped date and no
    ``TICKER field reason`` line in ``explanations``."""
    explained = {
        (canonical_field_instrument_id(parts[0]), parts[1])
        for parts in (line.split(maxsplit=2) for line in explanations.splitlines())
        if len(parts) == 3
    }
    needed = {(m.instrument_id, m.field_name) for m in comparison.missing}
    needed |= {(d.instrument_id, d.field_name) for d in comparison.differences if d.dropped}
    return sorted(needed - explained)
