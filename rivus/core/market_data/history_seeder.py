"""History Seeder - Pre-load Historical Bars for Live/Paper Trading Warmup

Warmup is per frequency, always from the strategy's ``required_warmup_bars()``; a frequency missing
from the map is a programming error, never a default.
"""

import logging
from datetime import datetime, timezone
from typing import Dict, List

from rivus.core.market_data.bars.bar_builder import (
    FREQUENCY_DELTAS,
    Frequency,
)
from rivus.core.market_data.bars.bar_builder import Bar as StageBar
from rivus.core.market_data.bars.price_splits import split_adjusted_bar_list
from rivus.core.market_data.bars.rest_conversion import convert_rest_bar_to_engine_bar
from rivus.core.market_data.client import Bar as RestBar
from rivus.core.market_data.client import MarketDataClient
from rivus.core.market_data.errors.warmup_seed_error import WarmupFetch, WarmupSeedError
from rivus.core.market_data.warmup import warmup_seed_window

logger = logging.getLogger(__name__)

# Mapping from frequency string to Frequency enum for quick lookup.
# Built once at module level from the Frequency enum itself.
_FREQUENCY_STRING_TO_ENUM: Dict[str, Frequency] = {f.value: f for f in Frequency}


class HistorySeeder:
    """Seeds historical bars from REST API into engine bar history."""

    def __init__(self, client: MarketDataClient):
        """Initialize the history seeder."""
        self._client = client

    def seed(
        self,
        instruments: List[str],
        frequencies: List[str],
        warmup_bars_by_frequency: Dict[str, int],
    ) -> Dict[str, Dict[str, List[StageBar]]]:
        """Fetch historical bars in engine format, ascending by timestamp.

        Raises:
            WarmupSeedError: A venue fetch failed (``from`` the venue error).
            ValueError: Empty or unsupported frequencies, a frequency missing from
                ``warmup_bars_by_frequency``, or a negative value there.
        """
        self._validate_inputs(frequencies, warmup_bars_by_frequency)

        if not instruments:
            return {}

        # Resolve frequency strings to enum values up front
        freq_enums = self._resolve_frequencies(frequencies)

        now = datetime.now(timezone.utc)
        result: Dict[str, Dict[str, List[StageBar]]] = {}

        for instrument_id in instruments:
            result[instrument_id] = {}

            for freq_str in frequencies:
                freq_enum = freq_enums[freq_str]
                delta = FREQUENCY_DELTAS[freq_enum]

                bars_needed = warmup_bars_by_frequency[freq_str]

                window = warmup_seed_window(now, delta, bars_needed)
                if window is None:
                    result[instrument_id][freq_str] = []
                    continue
                start, end = window

                logger.info(
                    f"Seeding {instrument_id} @ {freq_str}: "
                    f"{bars_needed} bars from {start} to {end}"
                )

                # The conversion is inside the boundary too: a malformed venue
                # response fails here, and its field values must not reach the
                # tenant-visible message any more than a response body may.
                try:
                    rest_bars = self._client.get_historical_bars(
                        instrument_id, start, end, freq_str
                    )
                    stage_bars = [
                        self._convert_bar(bar, freq_enum)
                        for bar in split_adjusted_bar_list(rest_bars, freq_str)
                    ]
                except Exception as cause:  # sanctioned: venue REST boundary, re-raised typed
                    raise WarmupSeedError(
                        WarmupFetch(
                            instrument_id=instrument_id,
                            frequency=freq_str,
                            endpoint=f"{type(self._client).__name__}.get_historical_bars",
                            start=start,
                            end=end,
                            declared_bars=bars_needed,
                        ),
                        cause,
                    ) from cause

                # Sort ascending by timestamp
                stage_bars.sort(key=lambda b: b.timestamp)

                result[instrument_id][freq_str] = stage_bars

                logger.info(f"Seeded {len(stage_bars)} bars for {instrument_id} @ {freq_str}")

        return result

    @staticmethod
    def _convert_bar(rest_bar: RestBar, frequency: Frequency) -> StageBar:
        """Convert a client ``Bar`` to a sealed Stage A ``Bar`` via shared REST conversion."""
        return convert_rest_bar_to_engine_bar(rest_bar, frequency)

    @staticmethod
    def _validate_inputs(
        frequencies: List[str],
        warmup_bars_by_frequency: Dict[str, int],
    ) -> None:
        """Validate seed() arguments."""
        if not frequencies:
            raise ValueError("frequencies must not be empty; provide at least one frequency string")

        for freq_str in frequencies:
            if freq_str not in _FREQUENCY_STRING_TO_ENUM:
                supported = sorted(_FREQUENCY_STRING_TO_ENUM.keys())
                raise ValueError(
                    f"Unsupported frequency '{freq_str}'. Supported frequencies: {supported}"
                )

        uncovered = [freq for freq in frequencies if freq not in warmup_bars_by_frequency]
        if uncovered:
            raise ValueError(
                "warmup_bars_by_frequency must cover every requested frequency; missing "
                f"{sorted(uncovered)} (declared: {sorted(warmup_bars_by_frequency)})"
            )

        for freq_str, bars_needed in warmup_bars_by_frequency.items():
            if bars_needed < 0:
                raise ValueError(
                    "warmup_bars_by_frequency values must be non-negative, got "
                    f"{bars_needed} for frequency {freq_str!r}"
                )

    @staticmethod
    def _resolve_frequencies(
        frequencies: List[str],
    ) -> Dict[str, Frequency]:
        """Resolve frequency strings to Frequency enum values."""
        return {f: _FREQUENCY_STRING_TO_ENUM[f] for f in frequencies}
