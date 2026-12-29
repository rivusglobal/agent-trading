"""Identity of one shared bar stream: an instrument at one frequency."""

from __future__ import annotations

from dataclasses import dataclass
from urllib.parse import quote

from rivus.core.market_data.bar_stream.constant import SHARED_BAR_KEY_PREFIX
from rivus.core.market_data.bar_stream.trade_print_screen import safe_log_text


@dataclass(frozen=True)
class StreamKey:
    instrument_id: str
    frequency: str  # ``Frequency.value``

    def __repr__(self) -> str:
        """Log-safe: the instrument id is vendor-controlled, so every message may embed a key."""
        return (
            f"StreamKey(instrument_id={safe_log_text(self.instrument_id)}, "
            f"frequency={safe_log_text(self.frequency)})"
        )

    @property
    def key_prefix(self) -> str:
        return f"{SHARED_BAR_KEY_PREFIX}/{quote(self.instrument_id, safe='')}/{self.frequency}"
