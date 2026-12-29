"""The one place an IC evaluation's forward-return horizons are resolved.

Two different questions are answered here, and they must not be conflated:
The multi-horizon curve is diagnostic only; every gate metric uses the one horizon the worldview
declared, never a max over horizons.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from datetime import datetime, timedelta
from typing import Final, Sequence

from pydantic import StrictBool, TypeAdapter, ValidationError

from rivus.core.market_data.bars.bar_builder import FREQUENCY_DELTAS, Frequency
from rivus.core.research.features.alpha.errors import AlphaConfigInvalidError
from rivus.core.research.features.bar.grid import BarGrid

# Eval-config / job-meta key that turns the diagnostic multi-horizon curve ON.
# Default OFF: an evaluation measures the ONE gate horizon its worldview
# declared and computes nothing else unless a caller explicitly asks
# for the curve. The key travels dispatch request -> job meta -> eval cfg, so it
# is named once here rather than spelled as a literal at each hop.
DIAGNOSTIC_HORIZON_CURVE_CFG_KEY: Final[str] = "diagnostic_horizon_curve"

_STRICT_BOOL: Final[TypeAdapter[bool]] = TypeAdapter(StrictBool)


# This function is the deserialization boundary for the opt-in: ``source`` is an
# eval cfg or a persisted job meta, i.e. JSON some other process wrote, and the
# strict bool decode below turns it into a typed bool.
def diagnostic_horizon_curve_requested(source: Mapping[str, object]) -> bool:
    """Read the diagnostic-curve opt-in. Strictly a ``bool`` or absent (default off):
    truthiness would read the string ``"false"`` as on.
    """
    if DIAGNOSTIC_HORIZON_CURVE_CFG_KEY not in source:
        return False
    value = source[DIAGNOSTIC_HORIZON_CURVE_CFG_KEY]
    if value is None:
        return False
    # Strict: only a real bool passes (not 0/1, not "true"); the decode error is dropped so only
    # this module's own message, which names the offending value, is raised.
    try:
        return _STRICT_BOOL.validate_python(value, strict=True)
    except ValidationError:
        raise AlphaConfigInvalidError(
            f"{DIAGNOSTIC_HORIZON_CURVE_CFG_KEY!r} must be a bool or absent, got "
            f"{value!r} ({type(value).__name__})"
        ) from None


# Membership of the DIAGNOSTIC multi-horizon curve (:func:`resolve_horizon_bars`).
# This is a chosen set of columns to plot decay against, NOT the vocabulary a
# worldview's declared ``horizon`` must belong to: a worldview declares whatever
# wall-clock horizon it trades at (``"5d"``), and
# :func:`resolve_gate_horizon_bars` parses that label directly. Coupling the two
# is what made a ``horizon "5d"`` worldview unevaluable — every dispatched job
# raised ``unknown horizon '5d'`` before measuring anything.
#
# Sub-hour entries exist because four production worldviews declare one:
# the 15m BTC direction worldviews (and their -15s / -1s variants) declare ``horizon
# "15m"``, and the 15s one declares ``"1m"``. They are
# inert on an hourly or daily panel (``bars`` rounds to 0, which
# :func:`resolve_horizon_bars` already drops as sub-bar).
STANDARD_HORIZONS: Final[dict[str, timedelta]] = {
    "1s": timedelta(seconds=1),
    "15s": timedelta(seconds=15),
    "1m": timedelta(minutes=1),
    "15m": timedelta(minutes=15),
    "1h": timedelta(hours=1),
    "4h": timedelta(hours=4),
    "1d": timedelta(days=1),
    "2d": timedelta(days=2),
    "7d": timedelta(days=7),
}


def resolve_horizon_bars(frequency: Frequency, max_bars: int) -> dict[str, int]:
    """``{wall-clock label: forward bars}`` for a panel at ``frequency``.

    ``max_bars`` is the window's grid points. Labels collapsing onto a shorter label's
    bar count are dropped. Raises ``ValueError`` when none survive.
    """
    bar_delta = FREQUENCY_DELTAS[frequency]
    resolved: dict[str, int] = {}
    claimed: set[int] = set()
    for label, span in STANDARD_HORIZONS.items():
        bars = round(span / bar_delta)
        if bars < 1 or bars >= max_bars or bars in claimed:
            continue
        resolved[label] = bars
        claimed.add(bars)
    if not resolved:
        raise ValueError(
            f"resolve_horizon_bars: no horizon in {sorted(STANDARD_HORIZONS)} is measurable "
            f"on a {frequency.value} panel of {max_bars} bars (every candidate is shorter "
            f"than one bar or longer than the evaluation window)"
        )
    return resolved


# The declared-horizon grammar: <positive integer><unit>. Case-sensitive and
# lowercase, matching how every worldview stores its horizon ("15m", "1d").
_HORIZON_UNITS: Final[dict[str, timedelta]] = {
    "s": timedelta(seconds=1),
    "m": timedelta(minutes=1),
    "h": timedelta(hours=1),
    "d": timedelta(days=1),
    "w": timedelta(weeks=1),
}
# The count is bounded at six digits so an absurd label fails as this module's
# own ValueError rather than an unguarded OverflowError out of ``timedelta``
# (``int`` is arbitrary-precision, ``timedelta`` is not). 999999w is ~19000
# years — no evaluation window comes near it, and the over-window check would
# refuse anything close long before this bound bites.
_HORIZON_MAX_DIGITS: Final[int] = 6
_HORIZON_PATTERN: Final[re.Pattern[str]] = re.compile(
    rf"(\d{{1,{_HORIZON_MAX_DIGITS}}})({'|'.join(_HORIZON_UNITS)})"
)
# The grammar as a user-facing hint, shared by the parser's error and by callers that
# re-raise it without the submitted text.
HORIZON_GRAMMAR_HINT: Final[str] = (
    f"a declared horizon must be at most {_HORIZON_MAX_DIGITS} digits followed by one of "
    f"{sorted(_HORIZON_UNITS)} (e.g. '15m', '1d', '5d')"
)


class NonPositiveHorizonError(ValueError):
    """A horizon that matches the grammar but has a zero count."""


def parse_horizon_span(horizon: str) -> timedelta:
    """Parse a declared horizon label (``"5d"``, ``"15m"``) into its span: positive integer
    plus a ``_HORIZON_UNITS`` unit, nothing snapped or defaulted.

    Not ``pandas.Timedelta``: pandas 3 deprecates the lowercase ``d`` stored horizons use.
    """
    match = _HORIZON_PATTERN.fullmatch(horizon.strip())
    if match is None:
        raise ValueError(
            f"parse_horizon_span: unparseable horizon {horizon!r}; {HORIZON_GRAMMAR_HINT}"
        )
    count = int(match.group(1))
    if count < 1:
        raise NonPositiveHorizonError(
            f"parse_horizon_span: horizon {horizon!r} is not a positive duration, so no "
            "forward return can be measured at it"
        )
    return count * _HORIZON_UNITS[match.group(2)]


def declared_horizon_bars(frequency: Frequency, horizon: str) -> int:
    """Declared ``horizon`` in whole ``frequency`` bars: the one conversion shared by the
    alpha gate and the ML label horizon. A sub-bar horizon raises.
    """
    label = horizon.strip()
    bars = round(parse_horizon_span(label) / FREQUENCY_DELTAS[frequency])
    if bars < 1:
        raise ValueError(
            f"horizon {label!r} is shorter than one {frequency.value} bar, so no "
            "forward return can be measured at it"
        )
    return bars


def resolve_gate_horizon_bars(frequency: Frequency, horizon: str, max_bars: int) -> int:
    """The forward-bar count of a worldview's declared ``horizon``: THE one conversion for
    every gate metric.

    Unknown, sub-bar or uncompletable horizons raise; never snapped, never the
    best-scoring horizon (post-hoc selection). Callers union the count into the curve.
    """
    label = horizon.strip()
    bars = declared_horizon_bars(frequency, label)
    if bars >= max_bars:
        raise ValueError(
            f"resolve_gate_horizon_bars: horizon {label!r} needs {bars} forward "
            f"{frequency.value} bars but the evaluation window holds only {max_bars}, so no "
            f"timestamp has a complete forward return at it"
        )
    return bars


def resolve_horizons_for_windows(
    bar_grid: BarGrid, windows: Sequence[tuple[datetime, datetime]]
) -> dict[str, int]:
    """:func:`resolve_horizon_bars` against the SHORTEST window, so IS and OOS share only
    horizons both can measure.
    """
    return resolve_horizon_bars(
        bar_grid.bar_frequency,
        max_bars=_shortest_window_bars(bar_grid, windows),
    )


def _shortest_window_bars(bar_grid: BarGrid, windows: Sequence[tuple[datetime, datetime]]) -> int:
    if not windows:
        raise ValueError("_shortest_window_bars: at least one window is required")
    return min(len(bar_grid.points_in_range(start, end)) for start, end in windows)


def gate_horizon_bars_for_windows(
    bar_grid: BarGrid, horizon: str, windows: Sequence[tuple[datetime, datetime]]
) -> int:
    """:func:`resolve_gate_horizon_bars` against the SHORTEST of several windows."""
    return resolve_gate_horizon_bars(
        bar_grid.bar_frequency,
        horizon,
        max_bars=_shortest_window_bars(bar_grid, windows),
    )
