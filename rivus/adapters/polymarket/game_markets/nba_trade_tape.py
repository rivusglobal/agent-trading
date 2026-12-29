"""On-disk layout of the per-game NBA Polymarket COMBINED trade tape (single owner).

    <root>/<game_id>.parquet        one row per taker trade of EITHER token, YES-equivalent,
                                    sorted by (timestamp, YES before NO, identity)
        columns: timestamp (UTC, whole seconds), price (str Decimal, the YES price: a NO-token
                 trade at q is stored at 1 - q), size (str Decimal), side ("buy"|"sell" of YES:
                 a NO-token BUY is stored as "sell"), transaction_hash, proxy_wallet,
                 asset_id (the ORIGINAL token the taker traded: yes_token_id or no_token_id)
    <root>/<game_id>.complete.json  completeness record, written AFTER the parquet:
        game_id, condition_id, yes_token_id, no_token_id, start_ts, end_ts (epoch s, half-open
        window the tape is proven complete for), trade_count, total_size (str Decimal),
        schema_version (``TAPE_SCHEMA_VERSION``)

YES-taker and NO-taker rows are separate trades (0 shared transaction hashes), so volume is the
sum over ALL rows. Ties within a second are ordered YES before NO by convention (the venue gives
no intra-second sequence). A tape without its completeness record is treated as absent; a record
without the current ``schema_version`` is the legacy YES-only tape and is refused loudly. The
producer-side reader is
:class:`NbaTradeVolumeLoader`; the offline fetcher is ``scripts/fetch_polymarket_nba_trades.py``
(trade source: public read-only Data API).
``<root>`` defaults to ``${RIVUS_DATA_ROOT}/polymarket_nba_trades``.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from decimal import Decimal
from pathlib import Path
from typing import List, Sequence

import pandas as pd

from rivus.adapters.polymarket.game_markets.nba_tape_types import NbaTapeMarket
from rivus.adapters.polymarket.game_markets.trade_tape_errors import MissingTradeTapeError
from rivus.adapters.polymarket.market_data.trade_types import PolymarketTrade
from rivus.core.market_data.paths import get_rivus_data_root
from rivus.core.prediction_markets.constant import NBA_TRADE_BAR_SOURCE_VERSION
from rivus.core.prediction_markets.data.constant import TAPE_DIRNAME, TAPE_SCHEMA_VERSION


@dataclass(frozen=True)
class TradeTapeRecord:
    """Completeness record: the tape holds EVERY taker trade (both tokens) in ``[start_ts,
    end_ts)``."""

    game_id: str
    condition_id: str
    yes_token_id: str
    no_token_id: str
    start_ts: int
    end_ts: int
    trade_count: int
    total_size: str
    schema_version: int


def default_tape_root() -> Path:
    return get_rivus_data_root() / TAPE_DIRNAME


def tape_path(root: Path, game_id: str) -> Path:
    return root / f"{game_id}.parquet"


def record_path(root: Path, game_id: str) -> Path:
    return root / f"{game_id}.complete.json"


def tape_files_exist(root: Path, game_id: str) -> bool:
    return tape_path(root, game_id).exists() and record_path(root, game_id).exists()


def tape_is_complete(root: Path, game_id: str) -> bool:
    """Both files exist AND the record is the current schema (a legacy tape is NOT complete)."""
    return (
        tape_files_exist(root, game_id)
        and json.loads(record_path(root, game_id).read_text()).get("schema_version")
        == TAPE_SCHEMA_VERSION
    )


def read_tape_record(root: Path, game_id: str) -> TradeTapeRecord:
    """The game's completeness record; a missing/foreign ``schema_version`` is refused loudly."""
    raw = json.loads(record_path(root, game_id).read_text())
    if raw.get("schema_version") != TAPE_SCHEMA_VERSION:
        raise MissingTradeTapeError(
            game_id,
            f"tape under {root} has schema_version={raw.get('schema_version')!r}, expected "
            f"{TAPE_SCHEMA_VERSION} (the combined YES+NO tape). An unversioned tape holds the YES "
            "taker rows only and understates volume ~2x: re-fetch it with "
            "scripts/migrate_nba_trade_tapes.py (docs/data/nba_trade_tape_migration.md).",
        )
    return TradeTapeRecord(**raw)


def tape_prices(tape_dir: Path, game_ids: List[str]) -> pd.DataFrame:
    """``game_id, timestamp, yes_price, price_source``: every real trade of each complete tape."""
    frames = [
        pd.read_parquet(tape_path(tape_dir, game_id), columns=["timestamp", "price"])
        .rename(columns={"price": "yes_price"})
        .assign(game_id=game_id, price_source=NBA_TRADE_BAR_SOURCE_VERSION)
        for game_id in game_ids
    ]
    if not frames:
        return pd.DataFrame(columns=["game_id", "timestamp", "yes_price", "price_source"])
    return pd.concat(frames, ignore_index=True)


def write_trade_tape(
    root: Path,
    game_id: str,
    market: NbaTapeMarket,
    trades: Sequence[PolymarketTrade],
) -> TradeTapeRecord:
    """Persist a complete tape: parquet first (atomic rename), completeness record last."""
    root.mkdir(parents=True, exist_ok=True)
    foreign = {t.asset_id for t in trades} - {market.yes_token_id, market.no_token_id}
    if foreign:
        raise ValueError(f"trades of game {game_id} on tokens outside the market: {foreign}")
    frame = pd.DataFrame(
        {
            "timestamp": pd.to_datetime([t.timestamp for t in trades], utc=True),
            "price": [str(t.price) for t in trades],
            "size": [str(t.size) for t in trades],
            "side": [t.side for t in trades],
            "transaction_hash": [t.transaction_hash for t in trades],
            "proxy_wallet": [t.proxy_wallet for t in trades],
            "asset_id": [t.asset_id for t in trades],
        }
    )
    final = tape_path(root, game_id)
    tmp = final.with_suffix(".parquet.tmp")
    frame.to_parquet(tmp, engine="pyarrow", index=False)
    os.replace(tmp, final)
    record = TradeTapeRecord(
        game_id=game_id,
        condition_id=market.condition_id,
        yes_token_id=market.yes_token_id,
        no_token_id=market.no_token_id,
        start_ts=market.start_ts,
        end_ts=market.end_ts,
        trade_count=len(trades),
        total_size=str(sum((t.size for t in trades), Decimal("0"))),
        schema_version=TAPE_SCHEMA_VERSION,
    )
    rec_final = record_path(root, game_id)
    rec_tmp = rec_final.with_suffix(".json.tmp")
    rec_tmp.write_text(json.dumps(asdict(record), sort_keys=True))
    os.replace(rec_tmp, rec_final)
    return record
