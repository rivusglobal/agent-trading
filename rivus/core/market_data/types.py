"""Small value types and enums of ``rivus.core.market_data``."""

from __future__ import annotations

from dataclasses import dataclass

from rivus.core.trading.realtime.frequency_canonicalization import canonical_frequency


@dataclass(frozen=True)
class GapRecoveryPolicy:
    """Controls whether unrecoverable buckets may be represented as empty bars."""

    empty_fill_frequencies: frozenset[str] = frozenset()

    def permits_empty_fill(self, frequency: str) -> bool:
        return canonical_frequency(frequency) in self.empty_fill_frequencies


@dataclass(frozen=True)
class ReconnectPolicy:
    delay_seconds: float
    max_reconnects: int
