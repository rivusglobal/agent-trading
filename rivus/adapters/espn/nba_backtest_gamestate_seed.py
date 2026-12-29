"""The backtest source of the declared game-state fields.

No look-ahead: a sidecar row is stamped at its bar's CLOSE and holds the state as of that close,
the parent staged it with every stamp already moved forward by the ESPN publication
delay of the run (``RivusConfig.feed_delay``, 0 when none is declared; the child never sees an
unshifted row and has no delay of its own), and the store's as-of cut never shows an observation
after ``ctx.timestamp``. A decision before the first shifted observation reads no
state, as live does before the first play is published. A game with no staged sidecar raises (the
declared read); a bar close with no sidecar row raises ``NbaGamestateRowMissingError`` in the
parent's universe screen, before the replay starts.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Callable, Iterable, Sequence

import pandas as pd

from rivus.adapters.polymarket.game_markets.nba_errors import (
    NbaGamestateRowMissingError,
    NbaGamestateValueMissingError,
)
from rivus.adapters.polymarket.game_markets.sports_backtest_gamestate_seed import seed_sports_game
from rivus.adapters.polymarket.game_markets.sports_bar_types import GamestateSeedSource
from rivus.adapters.polymarket.instrument_prefix import NBA_PREFIX, SPORTS_PREFIX
from rivus.core.market_data.closure.object import closure_object_root, declared_object_path
from rivus.core.market_data.closure.types import ClosureObjectKind, ClosureObjectRequirement
from rivus.core.market_data.fields.field.store import FieldStore
from rivus.core.market_data.fields.field.types import FieldObservation
from rivus.core.prediction_markets.game_market.game_slug_league import (
    game_slug,
    is_line_market_slug,
)
from rivus.core.prediction_markets.game_market.gamestate_fields import SPORTS_GAMESTATE_FIELD_NAMES
from rivus.core.prediction_markets.game_market.nba_bar_file_convention import (
    ensure_nba_local_marker,
)
from rivus.core.prediction_markets.game_market.nba_gamestate_fields import (
    AUX_KEY_TO_GAMESTATE_FIELD,
)

_FIELD_TO_SIDECAR_COLUMN = {field: column for column, field in AUX_KEY_TO_GAMESTATE_FIELD.items()}


def _read_staged(
    root: Path, kind: ClosureObjectKind, instrument_id: str, frequency: str
) -> pd.DataFrame:
    path = declared_object_path(root, ClosureObjectRequirement(kind, instrument_id, frequency))
    ensure_nba_local_marker(path)
    frame = pd.read_parquet(io.BytesIO(path.read_bytes()))
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
    return frame.sort_values("timestamp").reset_index(drop=True)


def load_nba_game_sidecar(
    root: Path,
    instrument_id: str,
    frequency: str,
    field_names: Sequence[str],
    feed_delay_seconds: int,
) -> pd.DataFrame:
    """The staged sidecar of one game once it is fit to seed ``field_names``, else a typed error.

    The parent's universe-screen readiness check. The staged sidecar already carries the run's ESPN
    publication delay (the parent shifted it at staging), so the bar closes are compared after the
    same ``feed_delay_seconds``: a bar whose shifted state is not yet visible is the normal
    early-bar case, not a missing row, and the match is exactly the raw-stamp check.
    Raises :class:`NbaGamestateRowMissingError` (a bar close without a row) or
    :class:`NbaGamestateValueMissingError` (no rows, or NaN in a declared column).
    """
    sidecar = _read_staged(root, ClosureObjectKind.NBA_GAME_GAMESTATE, instrument_id, frequency)
    bars = _read_staged(root, ClosureObjectKind.NBA_GAME_BARS, instrument_id, frequency)
    bar_closes = (
        bars["timestamp"] + pd.Timedelta(frequency) + pd.Timedelta(seconds=feed_delay_seconds)
    )
    missing = bar_closes[~bar_closes.isin(sidecar["timestamp"])]
    if len(missing) > 0:
        raise NbaGamestateRowMissingError(
            instrument_id, list(pd.DatetimeIndex(missing).to_pydatetime())
        )
    columns = [_FIELD_TO_SIDECAR_COLUMN[field_name] for field_name in field_names]
    if sidecar.empty or sidecar[columns].isna().any().any():
        raise NbaGamestateValueMissingError(
            instrument_id, [c for c in columns if sidecar.empty or sidecar[c].isna().any()]
        )
    return sidecar


def _seed_game(
    store: FieldStore,
    instrument_id: str,
    frequency: str,
    field_names: Sequence[str],
) -> None:
    sidecar = _read_staged(
        closure_object_root(), ClosureObjectKind.NBA_GAME_GAMESTATE, instrument_id, frequency
    )
    timestamps = pd.DatetimeIndex(sidecar["timestamp"]).to_pydatetime()
    for field_name in field_names:
        values = sidecar[_FIELD_TO_SIDECAR_COLUMN[field_name]].astype(float)
        store.append_many(
            instrument_id,
            field_name,
            [
                FieldObservation(timestamp=t, value=v)
                for t, v in zip(timestamps, values, strict=False)
            ],
        )


_SOURCES = (
    GamestateSeedSource(
        prefix=NBA_PREFIX,
        label="NBA",
        fields=frozenset(_FIELD_TO_SIDECAR_COLUMN),
        seed_game=_seed_game,
    ),
    GamestateSeedSource(
        prefix=SPORTS_PREFIX,
        label="sports",
        fields=frozenset(SPORTS_GAMESTATE_FIELD_NAMES),
        seed_game=seed_sports_game,
    ),
)


def gamestate_field_seed(
    required_fields: Iterable[str],
    instruments: Iterable[str],
    frequency: str,
) -> Callable[[FieldStore], None] | None:
    """The seed for the declared game-state names, or ``None`` when none is declared.

    Each declared name belongs to one :class:`GamestateSeedSource` (NBA ``gs_*``, sports
    ``sg_*``) and is served from that source's instruments. Raises when a name is declared but
    the run has no instrument of its source to serve it from: a declaration nothing can satisfy
    is a configuration error, not an empty read.
    """
    declared = list(dict.fromkeys(required_fields))
    run_instruments = list(dict.fromkeys(instruments))
    plan: list[tuple[GamestateSeedSource, list[str], list[str]]] = []
    for source in _SOURCES:
        field_names = [f for f in declared if f in source.fields]
        if not field_names:
            continue
        games = [
            i
            for i in run_instruments
            if i.startswith(source.prefix)
            and not (source.prefix == SPORTS_PREFIX and is_line_market_slug(game_slug(i)))
        ]
        if not games:
            raise ValueError(
                f"required_fields declares {source.label} gamestate fields {field_names} but "
                f"the run has no {source.prefix} instrument to read them from"
            )
        plan.append((source, field_names, games))
    if not plan:
        return None

    def seed(store: FieldStore) -> None:
        for source, field_names, games in plan:
            for game in games:
                source.seed_game(store, game, frequency, field_names)

    return seed
