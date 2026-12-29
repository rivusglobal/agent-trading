"""Bounded ``{reason: count}`` map written next to ``skipped_unit_count``."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping

from rivus.core.market_data.constant import (
    SKIPPED_UNIT_REASON_MAX_CHARS,
    SKIPPED_UNITS_SUMMARY_MAX_ROWS,
)

OMITTED_REASON_KEY = "_omitted"


def bound_skipped_unit_reasons(counts: Mapping[str, int]) -> dict[str, int]:
    """At most 50 reason keys. Extra keys collapse into ``_omitted`` (a key count).

    Ties keep first-seen order. ``_omitted`` is reserved and is never a reason key.
    """
    merged: Counter[str] = Counter()
    for key, value in counts.items():
        if (
            not isinstance(key, str)
            or not key
            or key == OMITTED_REASON_KEY
            or isinstance(value, bool)
            or not isinstance(value, int)
            or value < 0
        ):
            continue
        merged[key[:SKIPPED_UNIT_REASON_MAX_CHARS]] += value
    ranked = merged.most_common()
    if len(ranked) <= SKIPPED_UNITS_SUMMARY_MAX_ROWS:
        return dict(ranked)
    kept = dict(ranked[:SKIPPED_UNITS_SUMMARY_MAX_ROWS])
    kept[OMITTED_REASON_KEY] = len(ranked) - SKIPPED_UNITS_SUMMARY_MAX_ROWS
    return kept


def accepted_skipped_unit_reasons(value: object) -> dict[str, int] | None:
    """The stored map when it already has the writer's shape, else None (omit it)."""
    if not isinstance(value, dict):
        return None
    if len(value) > SKIPPED_UNITS_SUMMARY_MAX_ROWS + 1:
        return None
    parsed: dict[str, int] = {}
    for key, item in value.items():
        if (
            not isinstance(key, str)
            or not key
            or len(key) > SKIPPED_UNIT_REASON_MAX_CHARS
            or isinstance(item, bool)
            or not isinstance(item, int)
            or item < 0
        ):
            return None
        parsed[key] = item
    reason_keys = [key for key in parsed if key != OMITTED_REASON_KEY]
    if len(reason_keys) > SKIPPED_UNITS_SUMMARY_MAX_ROWS:
        return None
    return parsed
