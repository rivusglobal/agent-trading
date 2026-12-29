"""The backtest source of the ``sg_*`` sports gamestate fields.

A ``polymarket_sports:`` game's ESPN play rows are staged as the declared closure object
``SPORTS_GAME_GAMESTATE``. Each staged row becomes ONE observation at the row's wallclock, with
the values of :func:`row_field_values` -- exactly what the paper client appends per new row. There
is no bar grid here: the ``LAST_IN_GRID`` read of the store buckets the observations, so a
play-free bucket is NaN (never carried) in backtest and paper alike, and the as-of cut on read
keeps a play from being seen before it happened. A game with no staged object raises
``UndeclaredClosureReadError``.
"""

from __future__ import annotations

import io
from datetime import datetime
from typing import Sequence

import pandas as pd

from rivus.adapters.espn.nfl_summary_parser import row_field_values
from rivus.adapters.espn.play_row_frame import frame_to_rows
from rivus.core.market_data.closure.object import closure_object_root, declared_object_path
from rivus.core.market_data.closure.types import ClosureObjectKind, ClosureObjectRequirement
from rivus.core.market_data.fields.field.store import FieldStore
from rivus.core.market_data.fields.field.types import FieldObservation
from rivus.core.market_data.strictly_increasing_stamp import strictly_increasing_stamp


def seed_sports_game(
    store: FieldStore, instrument_id: str, frequency: str, field_names: Sequence[str]
) -> None:
    """Write the declared ``sg_*`` series of one staged game into ``store``."""
    path = declared_object_path(
        closure_object_root(),
        ClosureObjectRequirement(ClosureObjectKind.SPORTS_GAME_GAMESTATE, instrument_id, frequency),
    )
    rows = frame_to_rows(pd.read_parquet(io.BytesIO(path.read_bytes())))
    if not rows:
        raise ValueError(f"cannot seed {instrument_id}: zero staged rows")
    stamps: list[datetime] = []
    for row in rows:
        stamps.append(strictly_increasing_stamp(row.wallclock, stamps[-1] if stamps else None))
    values = [row_field_values(row) for row in rows]
    for field_name in field_names:
        store.append_many(
            instrument_id,
            field_name,
            [
                FieldObservation(timestamp=stamp, value=float(value[field_name]))
                for stamp, value in zip(stamps, values, strict=False)
            ],
        )
