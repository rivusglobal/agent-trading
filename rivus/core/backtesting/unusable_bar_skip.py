"""Backtest handling of an instrument whose replay bars are unusable.

A trading instrument with no contract spec, a prewarm-manifest gap, NBA bars outside
the window or no bars is dropped, counted, logged and stamped; a reference
instrument still fails. Units are excluded, never filled or densified. Universe
threshold: :mod:`rivus.core.market_data.closure.universe_skip`.
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Iterable, TypeVar

from rivus.core.backtesting.empty_history_skip import remove_dropped_instruments
from rivus.core.backtesting.skip_context import SkipContext
from rivus.core.backtesting.types import UnusableBarUnit
from rivus.core.backtesting.windowed_bar_source import unusable_bar_units_message
from rivus.core.market_data.closure.universe_skip import (
    display_id,
    record_skipped_units,
    skip_reason,
)

logger = logging.getLogger(__name__)

_BarsT = TypeVar("_BarsT")
_SpecT = TypeVar("_SpecT")


def drop_unusable_bar_instruments(
    ctx: SkipContext[_BarsT, _SpecT],
    units: Iterable[UnusableBarUnit],
    start: datetime,
    end: datetime,
) -> set[str]:
    """Remove each instrument with an unusable key from ``ctx.bars``, ``ctx.contract_specs`` and
    the config.
    """
    units = list(units)
    if not units:
        return set()
    unusable_references = [u for u in units if u.instrument_id in ctx.reference_ids]
    if unusable_references:
        raise RuntimeError(unusable_bar_units_message(unusable_references, start, end))
    first_unit: dict[str, UnusableBarUnit] = {}
    for unit in units:
        first_unit.setdefault(unit.instrument_id, unit)
    skipped: dict[str, str] = {}
    for instrument_id, first in first_unit.items():
        frequencies = sorted(
            u.frequency
            for u in units
            if u.instrument_id == instrument_id and u.cause is first.cause
        )
        reason = skip_reason(
            first.cause, instrument_id, ", ".join(display_id(f) for f in frequencies)
        )
        skipped[instrument_id] = reason
        logger.warning(
            "backtest_instrument_skipped",
            extra={"instrument_id": display_id(instrument_id), "reason": reason},
        )
    try:
        record_skipped_units(ctx.config, ctx.requested, skipped)
    except RuntimeError as exc:
        # The run fails (nothing usable, over the threshold, or no metadata to record on): keep the
        # original fail-loud evidence for the unusable keys.
        raise type(exc)(f"{exc} | {unusable_bar_units_message(units, start, end)}") from exc
    dropped = set(first_unit)
    remove_dropped_instruments(ctx.config, dropped, ctx.bars, ctx.contract_specs)
    return dropped
