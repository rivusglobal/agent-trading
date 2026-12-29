"""The data instruments and per-instrument cadences a run's config declares."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from rivus.core.infra.config.rivus_config import RivusConfig


def _all_data_instruments(config: RivusConfig) -> list[str]:
    return config.all_data_instruments()


def _frequencies_for_instrument(config: RivusConfig, instrument_id: str) -> list[str]:
    return config.frequencies_for_instrument(instrument_id)
