"""Canonicalize a realtime frequency string to its single preferred spelling.

Stream identity keys on ``(instrument_id, frequency)``, so two spellings must not read as two
streams. This mapping is the single source of truth.
"""

from __future__ import annotations

from typing import Final

_FREQUENCY_ALIASES: Final[dict[str, str]] = {"60s": "1m"}


def canonical_frequency(frequency: str) -> str:
    """Return ``frequency`` mapped to its canonical spelling (``60s`` -> ``1m``).

    Every other value passes through unchanged.
    """
    return _FREQUENCY_ALIASES[frequency] if frequency in _FREQUENCY_ALIASES else frequency
