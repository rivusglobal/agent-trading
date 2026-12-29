"""Eager-path empty-history handling for ``BacktestExecutor.prepare``.

A trading instrument with zero bars in the window is dropped, counted and listed on
the result; a reference instrument with none still fails. Universe threshold:
:mod:`rivus.core.market_data.closure.universe_skip`.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Dict, MutableMapping, TypeVar

from rivus.core.market_data.closure.absent_optional_references import (
    record_absent_optional_references,
)
from rivus.core.market_data.closure.types import SkipCause
from rivus.core.market_data.closure.universe_skip import (
    display_id,
    record_skipped_units,
    skip_reason,
    traded_instrument_count,
)

if TYPE_CHECKING:
    from rivus.core.infra.config.rivus_config import RivusConfig

logger = logging.getLogger(__name__)

_BarsT = TypeVar("_BarsT")
_SpecT = TypeVar("_SpecT")


def drop_empty_history_instruments(
    config: "RivusConfig",
    bars: Dict[str, Dict[str, list]],
    reference_ids: set[str],
    optional_reference_ids: set[str],
    contract_specs: MutableMapping[str, _SpecT],
) -> set[str]:
    """Remove instruments with an empty frequency from ``bars`` and every list mirroring them."""
    empty_freqs = {
        instrument_id: sorted(freq for freq, fetched in freq_map.items() if not fetched)
        for instrument_id, freq_map in bars.items()
    }
    empty_freqs = {instrument_id: freqs for instrument_id, freqs in empty_freqs.items() if freqs}
    missing_references = sorted(i for i in empty_freqs if i in reference_ids)
    if missing_references:
        raise RuntimeError(
            "Backtest bar history is empty for reference instrument(s): "
            + ", ".join(f"{i} @ {', '.join(empty_freqs[i])}" for i in missing_references)
            + ". A reference instrument must load real market data for the window — refusing "
            "to run a backtest that would silently produce zero trades."
        )
    absent_optional = {i for i in empty_freqs if i in optional_reference_ids}
    for instrument_id in absent_optional:
        bars.pop(instrument_id)
        contract_specs.pop(instrument_id, None)
        del empty_freqs[instrument_id]
    record_absent_optional_references(config, absent_optional)
    skipped: dict[str, str] = {}
    for instrument_id, freqs in empty_freqs.items():
        reason = skip_reason(SkipCause.NO_BARS, instrument_id, ", ".join(freqs))
        skipped[instrument_id] = reason
        logger.warning(
            "backtest_instrument_skipped",
            extra={"instrument_id": display_id(instrument_id), "reason": reason},
        )
    record_skipped_units(
        config, traded_instrument_count(bars, reference_ids | optional_reference_ids), skipped
    )
    dropped = set(empty_freqs)
    remove_dropped_instruments(config, dropped, bars, contract_specs)
    return dropped | absent_optional


def remove_dropped_instruments(
    config: "RivusConfig",
    dropped: set[str],
    bars: MutableMapping[str, _BarsT],
    contract_specs: MutableMapping[str, _SpecT],
) -> None:
    """Remove ``dropped`` from ``bars``, ``contract_specs`` and the config's instrument lists."""
    for instrument_id in dropped:
        bars.pop(instrument_id, None)
        contract_specs.pop(instrument_id, None)
    config.instruments = [i for i in config.instruments if i not in dropped]
    config.resolved_contract_specs = [
        row for row in config.resolved_contract_specs if row["instrument_id"] not in dropped
    ]
