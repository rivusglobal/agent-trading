"""Deterministic, offline-first NBA play-by-play parquet cache with REAL event times.

The ESPN gamestate ensurer (``espn_nba_gamestate_client``) writes the parquet through
``write_real_time_pbp``. A game whose real times cannot be established is flagged, never
synthesized: ``<game_id>.real_time_unavailable`` is written beside the key (typed reason,
``flag_real_time_unavailable``) and ``load_cached_pbp`` refuses it.

``load_cached_pbp(game_id)``
    Reads the parquet back. Offline only. Raises ``FileNotFoundError`` (no cache),
    ``NbaRealTimeUnavailableError`` (flagged game) or ``NbaPbpCacheSchemaError`` (a file from
    before the real-time columns, e.g. one carrying the synthesized ``wall_clock_utc``).

Cached PBP parquet schema (stable ordered columns, ``CACHED_PBP_COLUMNS``):
    event_num: str          -- EVENTNUM
    period: int             -- PERIOD
    real_time: timestamp[UTC] -- the event's REAL time at one-second resolution (ESPN wallclock)
    real_time_source: str   -- ``RealTimeSource`` value
    real_time_quality: str  -- ``RealTimeQuality`` value (exact | bounded_by_next)
    game_clock: str         -- PCTIMESTRING "MM:SS"
    home_score: int         -- SCOREHOME
    away_score: int         -- SCOREAWAY
    event_type: int         -- EVENTMSGTYPE
    team: str               -- "home" | "away" | "" derived from which of HOMEDESCRIPTION /
                               VISITORDESCRIPTION is non-empty
    event_description: str  -- HOMEDESCRIPTION or VISITORDESCRIPTION or NEUTRALDESCRIPTION
    player1_id: str         -- PLAYER1_ID (shooter)
    player2_id: str         -- PLAYER2_ID; empty on every cached row, assists come from the
                               description token, see ``pbp_gamestate_parser``
"""

from __future__ import annotations

import io
import json
import logging
from typing import Dict, List, Tuple

import pandas as pd

from rivus.adapters.espn.market_data.constant import NbaRealTimeUnavailableReason, RealTimeSource
from rivus.adapters.espn.market_data.types import EspnPbpPlay
from rivus.adapters.polymarket.game_markets.forward_types import RealTimeJoin
from rivus.adapters.polymarket.game_markets.nba_pbp_errors import (
    NbaPbpCacheSchemaError,
    NbaPbpLiveShapeError,
    NbaRealTimeUnavailableError,
)
from rivus.adapters.polymarket.game_markets.nba_real_time_join import join_real_times
from rivus.core.market_data.paths import get_storage_backend
from rivus.core.prediction_markets.data.constant import (
    NBA_PBP_KEY_PREFIX,
    NBA_PBP_UNAVAILABLE_SUFFIX,
)

logger = logging.getLogger(__name__)

# The only real_time_source values a study input may carry (see ``require_cached_feed_shape``).
CACHED_FEED_SOURCES = frozenset(
    {
        RealTimeSource.ESPN_HISTORICAL.value,
        RealTimeSource.ESPN_HISTORICAL_DAY_LATE_REPAIRED.value,
        RealTimeSource.ESPN_ONLY.value,
    }
)

BASE_PBP_COLUMNS: Tuple[str, ...] = (
    "event_num",
    "period",
    "game_clock",
    "home_score",
    "away_score",
    "event_type",
    "team",
    "event_description",
    "player1_id",
    "player2_id",
)

CACHED_PBP_COLUMNS: Tuple[str, ...] = (
    "event_num",
    "period",
    "real_time",
    "real_time_source",
    "real_time_quality",
    "game_clock",
    "home_score",
    "away_score",
    "event_type",
    "team",
    "event_description",
    "player1_id",
    "player2_id",
)


def pbp_cache_key(game_id: str) -> str:
    """Storage key of a game's cached PBP parquet."""
    return f"{NBA_PBP_KEY_PREFIX}/{game_id}.parquet"


def unavailable_key(game_id: str) -> str:
    """Storage key of a game's real-time-unavailable flag."""
    return f"{NBA_PBP_KEY_PREFIX}/{game_id}{NBA_PBP_UNAVAILABLE_SUFFIX}"


def _derive_team(home_desc: str, visitor_desc: str) -> str:
    """Attribute a play to "home"/"away"/"" from the V2 description columns.

    ``HOMEDESCRIPTION`` present wins over ``VISITORDESCRIPTION``; neither is neutral.
    """
    if home_desc:
        return "home"
    if visitor_desc:
        return "away"
    return ""


def base_frame(pbp_rows: List[Dict]) -> pd.DataFrame:
    """Map raw V2-schema PBP dicts to the cached schema WITHOUT the real-time columns."""
    records: List[Dict] = []
    for row in pbp_rows:
        home_desc = str(row.get("HOMEDESCRIPTION", "") or "")
        visitor_desc = str(row.get("VISITORDESCRIPTION", "") or "")
        neutral_desc = str(row.get("NEUTRALDESCRIPTION", "") or "")
        records.append(
            {
                "event_num": str(row.get("EVENTNUM", "")),
                "period": int(row.get("PERIOD", 0) or 0),
                "game_clock": str(row.get("PCTIMESTRING", "")),
                # NBA API emits None/"" for score on pre-game rows; 0 is the correct baseline
                "home_score": int(row.get("SCOREHOME", 0) or 0),
                # NBA API emits None/"" for score on pre-game rows; 0 is the correct baseline
                "away_score": int(row.get("SCOREAWAY", 0) or 0),
                "event_type": int(row.get("EVENTMSGTYPE", 0) or 0),
                "team": _derive_team(home_desc, visitor_desc),
                "event_description": home_desc or visitor_desc or neutral_desc,
                "player1_id": str(row.get("PLAYER1_ID", "") or ""),
                "player2_id": str(row.get("PLAYER2_ID", "") or ""),
            }
        )
    return pd.DataFrame(records, columns=list(BASE_PBP_COLUMNS))


def normalize_pbp_rows(pbp_rows: List[Dict]) -> pd.DataFrame:
    """Map LIVE ESPN PBP dicts to the cached schema (used by ``NbaLiveBarProducer`` and
    ``EspnNbaGamestateClient``).

    Every row must carry ``REALTIME`` (the ESPN wallclock, ISO 8601 UTC at one-second
    resolution), ``REALTIMESOURCE`` and ``REALTIMEQUALITY``: a row without them raises
    ``KeyError``; a stamp is never made up.
    """
    df = base_frame(pbp_rows)
    df["real_time"] = pd.to_datetime([row["REALTIME"] for row in pbp_rows], utc=True)
    df["real_time_source"] = [str(row["REALTIMESOURCE"]) for row in pbp_rows]
    df["real_time_quality"] = [str(row["REALTIMEQUALITY"]) for row in pbp_rows]
    return df[list(CACHED_PBP_COLUMNS)]


def with_real_times(
    game_id: str, base: pd.DataFrame, plays: Tuple[EspnPbpPlay, ...]
) -> Tuple[pd.DataFrame, RealTimeJoin]:
    """The cached-schema frame for ``base`` (NBA rows) with ESPN real times attached.

    Raises ``NbaRealTimeUnavailableError`` when the join is too weak or ESPN's list is truncated.
    """
    join = join_real_times(game_id, base, plays)
    df = base.copy()
    df["real_time"] = pd.to_datetime(list(join.real_times), utc=True)
    # Every row from the first shifted one on has a time that was moved back (RealTimeRepair).
    first_shifted = join.rows if join.repair is None else join.repair.first_shifted_row
    df["real_time_source"] = [
        (
            RealTimeSource.ESPN_HISTORICAL_DAY_LATE_REPAIRED.value
            if i >= first_shifted
            else RealTimeSource.ESPN_HISTORICAL.value
        )
        for i in range(join.rows)
    ]
    df["real_time_quality"] = [quality.value for quality in join.qualities]
    return df[list(CACHED_PBP_COLUMNS)], join


def write_real_time_pbp(game_id: str, df: pd.DataFrame) -> str:
    """Write the cached parquet (and clear a stale unavailable flag); returns its key."""
    backend = get_storage_backend()
    key = pbp_cache_key(game_id)
    buf = io.BytesIO()
    df.to_parquet(buf, engine="pyarrow", index=False)
    backend.write_bytes(key, buf.getvalue())
    if backend.exists(unavailable_key(game_id)):
        backend.delete(unavailable_key(game_id))
    return key


def flag_real_time_unavailable(error: NbaRealTimeUnavailableError) -> str:
    """Persist the typed reason beside the cache key; ``load_cached_pbp`` then refuses the game."""
    key = unavailable_key(error.game_id)
    payload = {"reason": error.reason.value, "detail": error.detail}
    get_storage_backend().write_bytes(key, json.dumps(payload).encode("utf-8"))
    return key


def load_cached_pbp_if_present(game_id: str) -> pd.DataFrame | None:
    """Read cached PBP for a game if stored, else ``None``.

    Still raises ``NbaRealTimeUnavailableError`` or ``NbaPbpCacheSchemaError`` when a flag or
    malformed file is present.
    """
    backend = get_storage_backend()
    flag = unavailable_key(game_id)
    if backend.exists(flag):
        payload = json.loads(backend.read_bytes(flag))
        raise NbaRealTimeUnavailableError(
            game_id, NbaRealTimeUnavailableReason(payload["reason"]), payload["detail"]
        )
    key = pbp_cache_key(game_id)
    if not backend.exists(key):
        return None
    df = pd.read_parquet(io.BytesIO(backend.read_bytes(key)), engine="pyarrow")
    if tuple(df.columns) != CACHED_PBP_COLUMNS:
        raise NbaPbpCacheSchemaError(game_id, key, df.columns)
    return df


def load_cached_pbp(game_id: str) -> pd.DataFrame:
    """Read cached PBP for a game (offline only).

    Raises ``NbaRealTimeUnavailableError`` for a game flagged without real event times.
    """
    df = load_cached_pbp_if_present(game_id)
    if df is None:
        key = pbp_cache_key(game_id)
        raise FileNotFoundError(
            f"No cached PBP for game_id={game_id!r} at key {key}; "
            "ensure the espn_nba_gamestate bars first (loading is offline-only, no live fetch)"
        )
    return df


def require_cached_feed_shape(game_id: str, pbp: pd.DataFrame) -> None:
    """Refuse a PBP frame that is not a study input (the RAISE path's precondition).

    Allowlist: every ``real_time_source`` must be ``espn_historical``,
    ``espn_historical_day_late_repaired`` or ``espn_only`` (the forward export). ``espn_live`` rows
    (written by ``NbaLiveBarProducer``: running score on every play, late-edited plays out of
    order),
    an empty, unknown or null value, and a non-empty frame with no such column are refused.
    ``load_cached_pbp``
    rejects a file without the column, so the column check only ever fires for a hand-built frame.
    """
    if pbp.empty:
        return  # no rows, no feed to judge (produce_bars writes nothing for it)
    if "real_time_source" not in pbp.columns:
        raise NbaPbpLiveShapeError(
            game_id, pbp_cache_key(game_id), ["<no real_time_source column>"]
        )
    sources = pbp["real_time_source"]
    if not sources.isin(CACHED_FEED_SOURCES).all():
        raise NbaPbpLiveShapeError(
            game_id, pbp_cache_key(game_id), [str(v) for v in sources.unique()]
        )
