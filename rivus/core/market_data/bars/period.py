"""Seconds per bar of an ``<N><s|m|h|d>`` frequency token."""

from __future__ import annotations

import re

from rivus.core.infra.config.value_text import closed_set_text
from rivus.core.market_data.bars.bar_builder import FREQUENCY_DELTAS, Frequency
from rivus.core.trading.engine.config import VALID_FREQUENCIES


def frequency_to_seconds(freq: str) -> int:
    """Seconds per bar for a frequency string such as "1m", "5m", "1h", "1d"."""
    match = re.fullmatch(r"([1-9][0-9]*)([smhd])", freq)
    if match is None:
        raise ValueError(f"Unsupported bar frequency {freq!r}")
    amount = int(match.group(1))
    multipliers = {"s": 1, "m": 60, "h": 3600, "d": 86400}
    return amount * multipliers[match.group(2)]


def frequency_seconds(freq: str) -> int:
    """Seconds per bar for a canonical ``VALID_FREQUENCIES`` member.

    This is the converter used by the market-data client factory (the NBA
    split feed's poll interval): it turns a declared engine bar cadence into
    runtime seconds, so the bars a session builds and the cadence at which
    they are sampled cannot drift. It reuses
    ``rivus.core.market_data.bars.bar_builder.FREQUENCY_DELTAS`` — the canonical frequency map —
    rather than adding a second one, and fails loud on any token outside
    ``VALID_FREQUENCIES``, including a ``Frequency`` member such as ``250ms``.

    It is deliberately **not** the only frequency→seconds converter in the
    tree: ``rivus/core/backtesting/funding_requirements.py``
    (``_frequency_token_to_seconds``) and
    ``rivus/adapters/polymarket/game_markets/nba_bar_source.py``
    (``_freq_to_seconds``) parse tokens themselves. Their grammars differ —
    they accept non-canonical tokens such as ``30s`` that this function rejects
    — so callers needing the canonical bar cadence must call this function
    rather than assume every converter agrees.
    """
    if freq not in VALID_FREQUENCIES:
        raise ValueError(
            f"unknown bar frequency {closed_set_text(freq, VALID_FREQUENCIES)}; expected one of "
            f"{VALID_FREQUENCIES}"
        )
    return int(FREQUENCY_DELTAS[Frequency(freq)].total_seconds())
