"""Reconstruct the flat gamestate ``row``/``prev_row`` from field reads
(``get_field(lookback=2)``).

Integers are stored as floats and rounded back so exact box-score comparisons hold.
A current bucket with no observation yields ``row`` ``None`` (skip); a missing
previous one ``prev_row`` ``None``.
"""

from __future__ import annotations

import math
from datetime import timedelta
from typing import Mapping, Protocol, runtime_checkable

from rivus.core.market_data.fields.data_context import (
    DataContext,
    read_field_or_none,
    read_raw_field_or_empty,
)
from rivus.core.market_data.fields.field.store import FieldStore
from rivus.core.prediction_markets.game_market.nba_gamestate_fields import (
    AUX_KEY_TO_GAMESTATE_FIELD,
)


@runtime_checkable
class GamestateFieldConsumer(Protocol):
    """A strategy that consumes gamestate from the engine-owned FieldStore.

    The paper engine injects its store via this explicit typed contract (not a
    ``hasattr`` probe) before streaming, so a gamestate strategy's paper/live path
    reads the field platform instead of the deleted aux channel.
    """

    def set_gamestate_field_store(self, store: FieldStore) -> None: ...


# The aux keys whose values are exact integers (scores, quarter, clock seconds,
# free throws made/attempted, assists). Rounded back from the float observation plane so
# equality/threshold
# comparisons in the strategy match the legacy int-typed aux exactly. The
# remaining keys (``*_fg_pct`` / ``*_ft_pct``) stay float.
_INTEGER_AUX_KEYS: frozenset[str] = frozenset(
    {
        "home_score",
        "away_score",
        "period",
        "game_clock_seconds",
        "home_ftm",
        "away_ftm",
        "home_fta",
        "away_fta",
        "home_ast",
        "away_ast",
    }
)


def _coerce(aux_key: str, value: float) -> int | float:
    """Round integer-typed gamestate keys back to ``int``; leave pct fields float."""
    if aux_key in _INTEGER_AUX_KEYS:
        return int(round(value))
    return float(value)


def read_gamestate_row_pair(
    ctx: DataContext, instrument_id: str
) -> tuple[Mapping[str, int | float] | None, Mapping[str, int | float] | None]:
    """``(row, prev_row)`` gamestate dicts from field reads on the context's ``bar_grid``.

    The two score fields anchor presence (every snapshot has both): NaN current scores
    give ``(None, None)``; an empty previous bucket ``(row, None)``.
    """
    current: dict[str, int | float] = {}
    previous: dict[str, int | float] = {}
    prev_has_any = False

    for aux_key, field_name in AUX_KEY_TO_GAMESTATE_FIELD.items():
        # Event-cadence gamestate fields with no observations yet return None; UnknownFieldError
        # still propagates.
        values = read_field_or_none(ctx, instrument_id, field_name, lookback=2)
        if values is None:
            continue
        cur_val = values[-1]
        prev_val = values[-2]
        if not math.isnan(cur_val):
            current[aux_key] = _coerce(aux_key, cur_val)
        if not math.isnan(prev_val):
            previous[aux_key] = _coerce(aux_key, prev_val)
            prev_has_any = True

    # No gamestate this bucket: the score anchors are absent -> skip (matches the
    # legacy "empty aux -> continue" branch). Partial coverage (some fields NaN)
    # cannot occur because every gamestate event writes all fourteen fields at the
    # same availability timestamp, so they always share a bucket.
    if "home_score" not in current or "away_score" not in current:
        return None, None

    prev_row = previous if prev_has_any else None
    return current, prev_row


def read_latest_gamestate_row_pair(
    ctx: DataContext, instrument_id: str, max_age: timedelta
) -> tuple[Mapping[str, int | float] | None, Mapping[str, int | float] | None]:
    """``(row, prev_row)`` from the latest gamestate known at ``ctx.timestamp``: the
    PAPER/LIVE read.

    The engine ingests an observation 35-70 s after its play time, so the decision
    bucket is still empty then. ``prev_row`` is the previous observation, not the
    previous bucket.
    """
    current: dict[str, int | float] = {}
    previous: dict[str, int | float] = {}
    for aux_key, field_name in AUX_KEY_TO_GAMESTATE_FIELD.items():
        observations = read_raw_field_or_empty(ctx, instrument_id, field_name, window=2)
        if not observations or ctx.timestamp - observations[-1].timestamp > max_age:
            continue
        current[aux_key] = _coerce(aux_key, observations[-1].value)
        if len(observations) == 2:
            previous[aux_key] = _coerce(aux_key, observations[-2].value)

    if "home_score" not in current or "away_score" not in current:
        return None, None
    return current, previous or None
