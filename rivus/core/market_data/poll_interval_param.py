"""Parse the user-authored ``poll_interval_s`` strategy param (library data layer)."""

from __future__ import annotations

from typing import Final, Mapping

# Same default as ``rivus.core.trading.realtime.constant.LIVE_NBA_DEFAULT_POLL_SECONDS``.
DEFAULT_POLL_INTERVAL_SECONDS: Final[int] = 30


def poll_interval_override(
    strategy_params: Mapping[str, object],
    *,
    default: int = DEFAULT_POLL_INTERVAL_SECONDS,
) -> int:
    """The run's ``poll_interval_s`` strategy param, or ``default`` (the one parse).

    A user-authored value: only a whole number of seconds is a poll. ``True`` (an ``int`` to
    Python), ``2.7`` (silently truncated), ``inf``, ``None`` and text are refused, never coerced.
    """
    value = strategy_params.get("poll_interval_s", default)
    if type(value) is int:
        return value
    if type(value) is float and value.is_integer():
        return int(value)
    raise ValueError(
        f"poll_interval_s must be a whole number of seconds, got a {type(value).__name__}"
    )
