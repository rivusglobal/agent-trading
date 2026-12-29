"""Turn the forward collector's captured games into the inputs of the per-game audit and the bar
producer (ESPN-only: no NBA stats rows exist for a forward game).
Writes only under ``out``. ``export_manifest.json`` keeps one record per game ever exported or
refused and every other file is rebuilt from it, so a re-run over any subset is idempotent. Run the
producer with ``RIVUS_STORAGE_LOCAL_ROOT=<out>/store``.

Output: ``store/artifacts/prediction_markets/nba_pbp/<game_id>.parquet`` (set
``RIVUS_STORAGE_LOCAL_ROOT=<out>/store``; also the audit's ``--pbp-dir``),
``espn_cache/{summary,scoreboard}/`` (``--espn-dir``), ``resolved_games.csv`` and
``prices_forward.parquet``.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, TypedDict

import pandas as pd

from rivus.adapters.espn.market_data.constant import FORWARD_EXPORT_ESPN_DIR, CaptureReason
from rivus.adapters.espn.market_data.event_id import is_valid_espn_event_id
from rivus.adapters.espn.market_data.only_pbp import (
    espn_only_pbp_frame,
    export_refusal,
    wallclock_et_date,
)
from rivus.adapters.polymarket.game_markets.pbp_first_seen_log import PbpFirstSeenLog
from rivus.adapters.polymarket.game_markets.pbp_first_seen_row import PbpFirstSeenRow
from rivus.core.prediction_markets.data.constant import (
    FORWARD_EXPORT_GAMES_COLUMNS,
    FORWARD_EXPORT_GAMES_FILE,
    FORWARD_EXPORT_MANIFEST,
    FORWARD_EXPORT_PRICES_FILE,
    FORWARD_EXPORT_SCOREBOARD_DIR,
    FORWARD_EXPORT_STORE_DIR,
    FORWARD_EXPORT_SUMMARY_DIR,
    FORWARD_EXPORT_WINDOW,
    FORWARD_PRICES_DIRNAME,
    FORWARD_STATUS_DIRNAME,
    PBP_PARQUET_SUBPATH,
    CaptureState,
    ExportRefusal,
)
from rivus.core.prediction_markets.data.nba_game_date import season_for_game_id


class ForwardExportRecord(TypedDict):
    """One manifest row: ``ForwardExportGame`` as JSON."""

    game_id: str
    game_date: str
    home: str
    away: str
    event_id: str
    rows: int
    removed_plays: int
    final_score: Optional[list[int]]
    pbp_state: str
    pbp_reason: Optional[str]
    refusal: Optional[str]


@dataclass(frozen=True)
class ForwardExportGame:
    """``event_id`` is ESPN's event id, derived from the play ids (``<event id><sequence>``; ""
    when the game has no plays or they do not name one event); ``rows`` is the number of plays the
    log currently lists; ``final_score`` is the running (home, away) score of the last play, None
    without plays. ``pbp_state`` / ``pbp_reason`` are the capture's own verdict on the log
    (``status/``), kept so a degraded capture (late first sighting, poll gap) stays visible next to
    the export. A refused game has ``refusal`` set."""

    game_id: str
    game_date: str
    home: str
    away: str
    event_id: str
    rows: int
    removed_plays: int
    final_score: Optional[Tuple[int, int]]
    pbp_state: CaptureState
    pbp_reason: Optional[CaptureReason]
    refusal: Optional[ExportRefusal]

    def to_record(self) -> ForwardExportRecord:
        """Boundary adapter: the manifest row."""
        return {
            "game_id": self.game_id,
            "game_date": self.game_date,
            "home": self.home,
            "away": self.away,
            "event_id": self.event_id,
            "rows": self.rows,
            "removed_plays": self.removed_plays,
            "final_score": None if self.final_score is None else list(self.final_score),
            "pbp_state": self.pbp_state.value,
            "pbp_reason": None if self.pbp_reason is None else self.pbp_reason.value,
            "refusal": None if self.refusal is None else self.refusal.value,
        }

    @classmethod
    def from_record(cls, record: ForwardExportRecord) -> "ForwardExportGame":
        score, reason, refusal = record["final_score"], record["pbp_reason"], record["refusal"]
        return cls(
            game_id=record["game_id"],
            game_date=record["game_date"],
            home=record["home"],
            away=record["away"],
            event_id=record["event_id"],
            rows=int(record["rows"]),
            removed_plays=int(record["removed_plays"]),
            final_score=None if score is None else (int(score[0]), int(score[1])),
            pbp_state=CaptureState(record["pbp_state"]),
            pbp_reason=None if reason is None else CaptureReason(reason),
            refusal=None if refusal is None else ExportRefusal(refusal),
        )


logger = logging.getLogger(__name__)


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _write_parquet(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    frame.to_parquet(tmp, engine="pyarrow", index=False)
    os.replace(tmp, path)


def espn_event_id(rows: Sequence[PbpFirstSeenRow]) -> Optional[str]:
    """ESPN's event id, from the play ids (``<event id><sequence number>``), or None unless
    every play of the game names the same all-digit event."""
    ids = {row.event_id.removesuffix(str(row.event_num)) for row in rows}
    only = next(iter(ids))
    clean = all(row.event_id == only + str(row.event_num) for row in rows)
    return only if len(ids) == 1 and clean and is_valid_espn_event_id(only) else None


def captured_game_ids(root: Path, dates: Sequence[str]) -> List[str]:
    """Game ids with a status record under ``root`` (those of ET ``dates`` when given), sorted."""
    ids: List[str] = []
    for path in sorted((root / FORWARD_STATUS_DIRNAME).glob("*.json")):
        if not dates or json.loads(path.read_text(encoding="utf-8"))["game_date"] in dates:
            ids.append(path.stem)
    return ids


def summarize(root: Path, game_id: str) -> tuple[ForwardExportGame, PbpFirstSeenLog]:
    """The game's capture facts and newest play list (read-only; no lock, nothing repaired).

    Raises:
        FileNotFoundError: the capture wrote no status record for the game (its date and teams
            are unknown, so there is nothing to record).
        ValueError: ``game_id`` is not a 10-digit NBA id or the status ``game_date`` is not an
            ISO date (both name output files).
    """
    season_for_game_id(game_id)
    status = json.loads((root / FORWARD_STATUS_DIRNAME / f"{game_id}.json").read_text("utf-8"))
    game_date = date.fromisoformat(status["game_date"]).isoformat()
    log = PbpFirstSeenLog(root, game_id, writable=False)
    rows = log.latest_rows()
    refusal = export_refusal(rows)
    event_id = espn_event_id(rows) if rows else None
    if refusal is None and event_id is None:
        refusal = ExportRefusal.EVENT_ID_AMBIGUOUS
    if refusal is None and wallclock_et_date(rows[0].espn_wallclock) != game_date:
        refusal = ExportRefusal.DATE_MISMATCH
    reason = status["pbp"]["reason"]
    game = ForwardExportGame(
        game_id=game_id,
        game_date=game_date,
        home=status["home"],
        away=status["away"],
        event_id=event_id or "",
        rows=len(rows),
        removed_plays=log.removed_count(),
        final_score=(rows[-1].home_score, rows[-1].away_score) if rows else None,
        pbp_state=CaptureState(status["pbp"]["state"]),
        pbp_reason=None if reason is None else CaptureReason(reason),
        refusal=refusal,
    )
    return game, log


def _load_manifest(out: Path) -> Dict[str, ForwardExportGame]:
    path = out / FORWARD_EXPORT_MANIFEST
    records = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    return {game_id: ForwardExportGame.from_record(r) for game_id, r in records.items()}


def _sync_directory(directory: Path, wanted: Dict[str, str]) -> None:
    """Write ``wanted`` (file name -> text) into ``directory`` and delete every other file in it."""
    for name, text in wanted.items():
        _write_text(directory / name, text)
    if directory.exists():
        for stale in directory.iterdir():
            if stale.is_file() and stale.name not in wanted:
                stale.unlink()


def _write_derived(root: Path, out: Path, manifest: Dict[str, ForwardExportGame]) -> None:
    """Rebuild every file that describes the SET of exported games from the manifest, deleting
    what describes a game (or date, or season) that is no longer exported."""
    exported = [manifest[g] for g in sorted(manifest) if manifest[g].refusal is None]
    games = pd.DataFrame(
        [(g.game_id, g.game_date, g.home, g.away, FORWARD_EXPORT_WINDOW) for g in exported],
        columns=list(FORWARD_EXPORT_GAMES_COLUMNS),
    )
    _write_text(out / FORWARD_EXPORT_GAMES_FILE, games.to_csv(index=False))

    boards: Dict[str, List[Dict[str, str]]] = {}
    for g in exported:
        boards.setdefault(g.game_date, []).append(
            {"id": g.event_id, "home": g.home, "away": g.away}
        )
    _sync_directory(
        out / FORWARD_EXPORT_ESPN_DIR / FORWARD_EXPORT_SCOREBOARD_DIR,
        {
            f"{day}.json": json.dumps(sorted(events, key=lambda e: e["id"]))
            for day, events in boards.items()
        },
    )

    prices_path = out / FORWARD_EXPORT_PRICES_FILE
    price_files = [
        root / FORWARD_PRICES_DIRNAME / f"{g.game_id}.parquet"
        for g in exported
        if (root / FORWARD_PRICES_DIRNAME / f"{g.game_id}.parquet").exists()
    ]
    if price_files:
        _write_parquet(
            prices_path, pd.concat([pd.read_parquet(f) for f in price_files], ignore_index=True)
        )
    else:
        prices_path.unlink(missing_ok=True)


def _write_manifest(out: Path, manifest: Dict[str, ForwardExportGame]) -> None:
    _write_text(
        out / FORWARD_EXPORT_MANIFEST,
        json.dumps(
            {g: manifest[g].to_record() for g in sorted(manifest)}, sort_keys=True, indent=1
        ),
    )


def export_games(root: Path, out: Path, game_ids: Sequence[str]) -> List[ForwardExportGame]:
    """Export (or refuse, with a typed reason) each game; returns one record per game id.

    Idempotent: the outputs of a game depend only on its captured log, and the set-level files are
    rebuilt from the manifest. A refused game writes no PBP/summary file; what an earlier export of
    it
    left behind (its PBP, summary, scoreboard entry, schedule row, prices) is removed.
    """
    manifest = _load_manifest(out)
    results: List[ForwardExportGame] = []
    for game_id in game_ids:
        game, log = summarize(root, game_id)
        previous = manifest.get(game_id)
        pbp_path = out / FORWARD_EXPORT_STORE_DIR / PBP_PARQUET_SUBPATH / f"{game_id}.parquet"
        summaries = out / FORWARD_EXPORT_ESPN_DIR / FORWARD_EXPORT_SUMMARY_DIR
        if previous is not None and previous.refusal is None and previous.event_id != game.event_id:
            (summaries / f"{previous.event_id}.json").unlink(missing_ok=True)
        if game.refusal is not None:
            pbp_path.unlink(missing_ok=True)
            (summaries / f"{game.event_id}.json").unlink(missing_ok=True)
        else:
            _write_parquet(pbp_path, espn_only_pbp_frame(log.latest_rows()))
            _write_text(summaries / f"{game.event_id}.json", json.dumps(log.as_summary()))
        logger.info(
            "nba_forward_export_game",
            extra={
                "game_id": game_id,
                "rows": game.rows,
                "refusal": None if game.refusal is None else game.refusal.value,
                "pbp_state": game.pbp_state.value,
            },
        )
        manifest[game_id] = game
        _write_manifest(out, manifest)  # per game: a failure mid-batch leaves files with a record
        results.append(game)
    _write_derived(root, out, manifest)
    return results
