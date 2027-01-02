"""The staged parquet form of ESPN play rows: ``SPORTS_GAME_GAMESTATE`` closure object."""

from __future__ import annotations

import io
import math
from typing import Sequence

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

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
_BASKETBALL_COUNT_BOUNDS = (0, 500)
_BASKETBALL_INT_COLUMNS = (
    "home_fgm",
    "away_fgm",
    "home_fga",
    "away_fga",
    "home_3pm",
    "away_3pm",
    "home_3pa",
    "away_3pa",
    "home_ftm",
    "away_ftm",
    "home_fta",
    "away_fta",
    "home_oreb",
    "away_oreb",
    "home_dreb",
    "away_dreb",
    "home_reb",
    "away_reb",
    "home_tov",
    "away_tov",
    "home_ast",
    "away_ast",
)
_OPTIONAL_INT_BOUNDS: dict[str, tuple[int, int]] = {
    "down": (1, 4),
    "distance": (1, 100),
    "yard_line": (0, 100),
    "yards_to_endzone": (1, 100),
    "home_skaters": (3, 5),
    "away_skaters": (3, 5),
    **{name: _BASKETBALL_COUNT_BOUNDS for name in _BASKETBALL_INT_COLUMNS},
}
_OPTIONAL_FLOAT_BOUNDS: dict[str, tuple[float, float]] = {
    "home_fg_pct": (0.0, 1.0),
    "away_fg_pct": (0.0, 1.0),
    "home_ft_pct": (0.0, 1.0),
    "away_ft_pct": (0.0, 1.0),
}
_OPTIONAL_BOOL_COLUMNS = (
    "home_possession",
    "is_turnover",
    "is_empty_net",
)
BASKETBALL_BOXSCORE_PARQUET_COLUMNS: tuple[str, ...] = (
    "home_fgm",
    "away_fgm",
    "home_fga",
    "away_fga",
    "home_fg_pct",
    "away_fg_pct",
    "home_3pm",
    "away_3pm",
    "home_3pa",
    "away_3pa",
    "home_ftm",
    "away_ftm",
    "home_fta",
    "away_fta",
    "home_ft_pct",
    "away_ft_pct",
    "home_oreb",
    "away_oreb",
    "home_dreb",
    "away_dreb",
    "home_reb",
    "away_reb",
    "home_tov",
    "away_tov",
    "home_ast",
    "away_ast",
)
_OPTIONAL_ALL_COLUMNS = (
    *_OPTIONAL_INT_BOUNDS,
    *_OPTIONAL_FLOAT_BOUNDS,
    *_OPTIONAL_BOOL_COLUMNS,
)
_COLUMNS = (*_REQUIRED_COLUMNS, *_OPTIONAL_ALL_COLUMNS)
_INT_COLUMNS = (
    "sequence",
    "home_score",
    "away_score",
    "period",
    "period_seconds_remaining",
)


def parquet_has_columns(raw_bytes: bytes, required_columns: Sequence[str]) -> bool:
    """Return True when the parquet schema metadata carries every column in ``required_columns``."""
    names = set(pq.read_schema(io.BytesIO(raw_bytes)).names)
    return all(col in names for col in required_columns)


def _opt_int_series(values: Sequence[int | None]) -> pd.Series:
    return pd.Series([math.nan if v is None else float(v) for v in values], dtype="float64")


def _opt_float_series(values: Sequence[float | None]) -> pd.Series:
    return pd.Series([math.nan if v is None else float(v) for v in values], dtype="float64")


def _opt_bool_series(values: Sequence[bool | None]) -> pd.Series:
    return pd.Series(
        [math.nan if v is None else (1.0 if v else 0.0) for v in values], dtype="float64"
    )


def rows_to_frame(rows: Sequence[EspnPlayRow]) -> pd.DataFrame:
    """One parquet row per play; ``timestamp`` is the play's wallclock (UTC)."""
    data: dict[str, object] = {
        "sequence": [r.sequence for r in rows],
        "timestamp": pd.to_datetime([r.wallclock for r in rows], utc=True),
        "home_score": [r.home_score for r in rows],
        "away_score": [r.away_score for r in rows],
        "period": [r.period for r in rows],
        "period_seconds_remaining": [r.period_seconds_remaining for r in rows],
        "ended": [r.ended for r in rows],
    }
    for name in _OPTIONAL_INT_BOUNDS:
        data[name] = _opt_int_series([getattr(r, name) for r in rows])
    for name in _OPTIONAL_FLOAT_BOUNDS:
        data[name] = _opt_float_series([getattr(r, name) for r in rows])
    for name in _OPTIONAL_BOOL_COLUMNS:
        data[name] = _opt_bool_series([getattr(r, name) for r in rows])
    return pd.DataFrame(data, columns=list(_COLUMNS))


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


def _read_optional_float_column(
    ordered: pd.DataFrame, name: str, bounds: tuple[float, float]
) -> list[float | None]:
    if name not in ordered.columns:
        return [None] * len(ordered)
    series = ordered[name]
    if not pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
        raise ValueError(f"staged {name!r} must be numeric, got {series.dtype}")
    lo, hi = bounds
    out: list[float | None] = []
    for raw in series:
        if pd.isna(raw):
            out.append(None)
            continue
        value = float(raw)
        if not math.isfinite(value) or not lo <= value <= hi:
            raise ValueError(f"staged {name!r} out of bounds [{lo}, {hi}], got {raw!r}")
        out.append(value)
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
    play-by-play columns absent from a legacy parquet read as ``None`` (emitted as NaN).
    """
    present_optional = [c for c in _OPTIONAL_ALL_COLUMNS if c in frame]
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

    opt_ints = {
        name: _read_optional_int_column(ordered, name, bounds)
        for name, bounds in _OPTIONAL_INT_BOUNDS.items()
    }
    opt_floats = {
        name: _read_optional_float_column(ordered, name, bounds)
        for name, bounds in _OPTIONAL_FLOAT_BOUNDS.items()
    }
    opt_bools = {name: _read_optional_bool_column(ordered, name) for name in _OPTIONAL_BOOL_COLUMNS}
    stamps = pd.DatetimeIndex(pd.to_datetime(ordered["timestamp"], utc=True)).to_pydatetime()
    seqs = list(ordered["sequence"])
    homes = list(ordered["home_score"])
    aways = list(ordered["away_score"])
    periods = list(ordered["period"])
    remainings = list(ordered["period_seconds_remaining"])
    endeds = list(ordered["ended"])
    return [
        EspnPlayRow(
            sequence=int(seqs[idx]),
            wallclock=stamps[idx],
            home_score=int(homes[idx]),
            away_score=int(aways[idx]),
            period=int(periods[idx]),
            period_seconds_remaining=int(remainings[idx]),
            ended=bool(endeds[idx]),
            down=opt_ints["down"][idx],
            distance=opt_ints["distance"][idx],
            yard_line=opt_ints["yard_line"][idx],
            yards_to_endzone=opt_ints["yards_to_endzone"][idx],
            home_possession=opt_bools["home_possession"][idx],
            is_turnover=opt_bools["is_turnover"][idx],
            home_skaters=opt_ints["home_skaters"][idx],
            away_skaters=opt_ints["away_skaters"][idx],
            is_empty_net=opt_bools["is_empty_net"][idx],
            home_fgm=opt_ints["home_fgm"][idx],
            away_fgm=opt_ints["away_fgm"][idx],
            home_fga=opt_ints["home_fga"][idx],
            away_fga=opt_ints["away_fga"][idx],
            home_fg_pct=opt_floats["home_fg_pct"][idx],
            away_fg_pct=opt_floats["away_fg_pct"][idx],
            home_3pm=opt_ints["home_3pm"][idx],
            away_3pm=opt_ints["away_3pm"][idx],
            home_3pa=opt_ints["home_3pa"][idx],
            away_3pa=opt_ints["away_3pa"][idx],
            home_ftm=opt_ints["home_ftm"][idx],
            away_ftm=opt_ints["away_ftm"][idx],
            home_fta=opt_ints["home_fta"][idx],
            away_fta=opt_ints["away_fta"][idx],
            home_ft_pct=opt_floats["home_ft_pct"][idx],
            away_ft_pct=opt_floats["away_ft_pct"][idx],
            home_oreb=opt_ints["home_oreb"][idx],
            away_oreb=opt_ints["away_oreb"][idx],
            home_dreb=opt_ints["home_dreb"][idx],
            away_dreb=opt_ints["away_dreb"][idx],
            home_reb=opt_ints["home_reb"][idx],
            away_reb=opt_ints["away_reb"][idx],
            home_tov=opt_ints["home_tov"][idx],
            away_tov=opt_ints["away_tov"][idx],
            home_ast=opt_ints["home_ast"][idx],
            away_ast=opt_ints["away_ast"][idx],
        )
        for idx in range(len(ordered))
    ]
