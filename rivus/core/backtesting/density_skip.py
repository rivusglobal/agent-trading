"""Backtest handling of a prediction contract whose bar density is below the floor.

A trading contract far short of the expected tradeable-window bars is dropped,
counted, logged and stamped on the result; a reference instrument still fails.
Universe threshold: :mod:`rivus.core.market_data.closure.universe_skip`.
"""

from __future__ import annotations

import logging
from typing import Iterable, TypeVar

from rivus.core.backtesting.empty_history_skip import remove_dropped_instruments
from rivus.core.backtesting.skip_context import SkipContext
from rivus.core.backtesting.trade_bar_density_gate import (
    BarDensityViolation,
    format_density_violations,
)
from rivus.core.market_data.closure.types import SkipCause
from rivus.core.market_data.closure.universe_skip import (
    display_id,
    record_skipped_units,
    skip_reason,
)

logger = logging.getLogger(__name__)

_BarsT = TypeVar("_BarsT")
_SpecT = TypeVar("_SpecT")


def drop_density_violating_instruments(
    ctx: SkipContext[_BarsT, _SpecT], violations: Iterable[BarDensityViolation]
) -> set[str]:
    """Remove each violating instrument from ``ctx.bars``, ``ctx.contract_specs`` and the config."""
    violations = list(violations)
    by_instrument: dict[str, list[str]] = {}
    for violation in violations:
        by_instrument.setdefault(violation.instrument_id, []).append(violation.frequency)
    if not by_instrument:
        return set()
    degraded_references = [v for v in violations if v.instrument_id in ctx.reference_ids]
    if degraded_references:
        raise RuntimeError(format_density_violations(degraded_references))
    skipped: dict[str, str] = {}
    for instrument_id, frequencies in by_instrument.items():
        reason = skip_reason(
            SkipCause.THIN_BARS,
            instrument_id,
            ", ".join(display_id(f) for f in sorted(frequencies)),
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
        # density evidence (realized/expected counts, ratio) that the old fail-loud message gave.
        raise type(exc)(f"{exc} | {format_density_violations(violations)}") from exc
    dropped = set(by_instrument)
    remove_dropped_instruments(ctx.config, dropped, ctx.bars, ctx.contract_specs)
    return dropped
