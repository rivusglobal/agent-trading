"""The staged parquet form of ESPN play rows: ``SPORTS_GAME_GAMESTATE`` closure object."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import pandas as pd

from rivus.adapters.espn.types import EspnPlayRow

_REQUIRED_COLUMNS = (
    "sequence",
    "timestamp",
    "home_score",
    "away_score",
    "period",
    "period_seconds_remaining",
    "ended",
)
_OPTIONAL_INT_BOUNDS: dict[str, tuple[int, int]] = {
    "down": (1, 4),
    "distance": (1, 100),
    "yard_line": (0, 100),
    "yards_to_endzone": (1, 100),
    "home_skaters": (3, 5),
    "away_skaters": (3, 5),
}
_OPTIONAL_BOOL_COLUMNS = (
    "home_possession",
    "is_turnover",
    "is_empty_net",
)
_COLUMNS = (*_REQUIRED_COLUMNS, *_OPTIONAL_INT_BOUNDS, *_OPTIONAL_BOOL_COLUMNS)
_INT_COLUMNS = (
    "sequence",
    "home_score",
    "away_score",
    "period",
    "period_seconds_remaining",
)


def _opt_int_series(values: Sequence[int | None]) -> pd.Series:
    return pd.Series([math.nan if v is None else float(v) for v in values], dtype="float64")


def _opt_bool_series(values: Sequence[bool | None]) -> pd.Series:
    return pd.Series(
        [math.nan if v is None else (1.0 if v else 0.0) for v in values], dtype="float64"
    )


def rows_to_frame(rows: Sequence[EspnPlayRow]) -> pd.DataFrame:
    """One parquet row per play; ``timestamp`` is the play's wallclock (UTC)."""
    return pd.DataFrame(
        {
            "sequence": [r.sequence for r in rows],
            "timestamp": pd.to_datetime([r.wallclock for r in rows], utc=True),
            "home_score": [r.home_score for r in rows],
            "away_score": [r.away_score for r in rows],
            "period": [r.period for r in rows],
            "period_seconds_remaining": [r.period_seconds_remaining for r in rows],
            "ended": [r.ended for r in rows],
            "down": _opt_int_series([r.down for r in rows]),
            "distance": _opt_int_series([r.distance for r in rows]),
            "yard_line": _opt_int_series([r.yard_line for r in rows]),
            "yards_to_endzone": _opt_int_series([r.yards_to_endzone for r in rows]),
            "home_possession": _opt_bool_series([r.home_possession for r in rows]),
            "is_turnover": _opt_bool_series([r.is_turnover for r in rows]),
            "home_skaters": _opt_int_series([r.home_skaters for r in rows]),
            "away_skaters": _opt_int_series([r.away_skaters for r in rows]),
            "is_empty_net": _opt_bool_series([r.is_empty_net for r in rows]),
        },
        columns=list(_COLUMNS),
    )


def _read_optional_int_column(
    ordered: pd.DataFrame, name: str, bounds: tuple[int, int]
) -> list[int | None]:
    if name not in ordered.columns:
        return [None] * len(ordered)
    series = ordered[name]
    if not pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
        raise ValueError(f"staged {name!r} must be numeric, got {series.dtype}")
    lo, hi = bounds
    out: list[int | None] = []
    for raw in series:
        if pd.isna(raw):
            out.append(None)
            continue
        value = float(raw)
        if not math.isfinite(value) or not value.is_integer():
            raise ValueError(f"staged {name!r} must be whole integer or NaN, got {raw!r}")
        whole = int(value)
        if not lo <= whole <= hi:
            raise ValueError(f"staged {name!r} out of bounds [{lo}, {hi}], got {whole}")
        out.append(whole)
    return out


def _read_optional_bool_column(ordered: pd.DataFrame, name: str) -> list[bool | None]:
    if name not in ordered.columns:
        return [None] * len(ordered)
    series = ordered[name]
    if not (pd.api.types.is_bool_dtype(series) or pd.api.types.is_numeric_dtype(series)):
        raise ValueError(f"staged {name!r} must be bool or 0/1 numeric, got {series.dtype}")
    out: list[bool | None] = []
    for raw in series:
        if pd.isna(raw):
            out.append(None)
            continue
        if isinstance(raw, (bool, np.bool_)):
            out.append(bool(raw))
            continue
        value = float(raw)
        if value not in (0.0, 1.0):
            raise ValueError(f"staged {name!r} must be 0.0, 1.0, or NaN, got {raw!r}")
        out.append(value == 1.0)
    return out


def frame_to_rows(frame: pd.DataFrame) -> list[EspnPlayRow]:
    """Inverse of :func:`rows_to_frame`, ordered by wallclock then sequence.

    The frame is read from a staged parquet, so its shape is checked: no nulls in the core
    columns, integer count columns and a bool ``ended`` (``bool(nan)`` is True and ``int(1.9)`` is
    1, so a corrupt cell must raise, not become a finished game or a truncated score). Optional
    play-by-play columns absent from a legacy 7-column parquet read as ``None`` (emitted as NaN).
    """
    present_optional = [c for c in (*_OPTIONAL_INT_BOUNDS, *_OPTIONAL_BOOL_COLUMNS) if c in frame]
    ordered = frame.loc[:, [*_REQUIRED_COLUMNS, *present_optional]].sort_values(
        ["timestamp", "sequence"]
    )
    if ordered.loc[:, list(_REQUIRED_COLUMNS)].isna().any().any():
        raise ValueError("staged sports gamestate frame has null cells")
    if ordered["ended"].dtype != bool:
        raise ValueError(f"staged 'ended' must be bool, got {ordered['ended'].dtype}")
    for name in _INT_COLUMNS:
        if not pd.api.types.is_integer_dtype(ordered[name]):
            raise ValueError(f"staged {name!r} must be integer, got {ordered[name].dtype}")
    downs = _read_optional_int_column(ordered, "down", _OPTIONAL_INT_BOUNDS["down"])
    distances = _read_optional_int_column(ordered, "distance", _OPTIONAL_INT_BOUNDS["distance"])
    yard_lines = _read_optional_int_column(ordered, "yard_line", _OPTIONAL_INT_BOUNDS["yard_line"])
    yards_to_endzones = _read_optional_int_column(
        ordered, "yards_to_endzone", _OPTIONAL_INT_BOUNDS["yards_to_endzone"]
    )
    home_possessions = _read_optional_bool_column(ordered, "home_possession")
    is_turnovers = _read_optional_bool_column(ordered, "is_turnover")
    home_skaters = _read_optional_int_column(
        ordered, "home_skaters", _OPTIONAL_INT_BOUNDS["home_skaters"]
    )
    away_skaters = _read_optional_int_column(
        ordered, "away_skaters", _OPTIONAL_INT_BOUNDS["away_skaters"]
    )
    is_empty_nets = _read_optional_bool_column(ordered, "is_empty_net")
    stamps = pd.DatetimeIndex(pd.to_datetime(ordered["timestamp"], utc=True)).to_pydatetime()
    return [
        EspnPlayRow(
            sequence=int(seq),
            wallclock=stamp,
            home_score=int(home),
            away_score=int(away),
            period=int(period),
            period_seconds_remaining=int(remaining),
            ended=bool(ended),
            down=down,
            distance=distance,
            yard_line=yard_line,
            yards_to_endzone=yards_to_endzone,
            home_possession=home_poss,
            is_turnover=turnover,
            home_skaters=h_skaters,
            away_skaters=a_skaters,
            is_empty_net=empty_net,
        )
        for (
            seq,
            stamp,
            home,
            away,
            period,
            remaining,
            ended,
            down,
            distance,
            yard_line,
            yards_to_endzone,
            home_poss,
            turnover,
            h_skaters,
            a_skaters,
            empty_net,
        ) in zip(
            ordered["sequence"],
            stamps,
            ordered["home_score"],
            ordered["away_score"],
            ordered["period"],
            ordered["period_seconds_remaining"],
            ordered["ended"],
            downs,
            distances,
            yard_lines,
            yards_to_endzones,
            home_possessions,
            is_turnovers,
            home_skaters,
            away_skaters,
            is_empty_nets,
            strict=False,
        )
    ]
