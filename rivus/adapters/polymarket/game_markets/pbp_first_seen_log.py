"""Append-only per-game log of ESPN plays with the instant each was first seen.

    <game_id>.jsonl         one ``PbpFirstSeenRow`` per line; a row is appended the first time a
                            play id is seen and again (revision + 1) if ESPN later serves
                            different content for it, drops it (``removed``) or serves it again.
                            Earlier lines are never rewritten.
    <game_id>.order.jsonl   ESPN's list order (play ids), written whenever a poll's order is not
                            just the previous order plus new plays at the end (ESPN inserts late
                            plays mid-list with high sequence numbers; the replay needs the list
                            order, not the sequence order).
    <game_id>.polls.jsonl   one line per poll attempt: poll_utc, ok, plays, new_rows, detail.
    <game_id>.lock          flock held while a writable log is open: a second writer on the same
                            root fails at construction instead of double-appending.

Restart-safe and idempotent: state is rebuilt from the files, so re-ingesting a payload that was
already logged appends nothing. A torn final line (crash mid-write) was never acknowledged, so a
writable log truncates it (logging the fragment); a read-only log ignores it.
"""

from __future__ import annotations

import fcntl
import json
import logging
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple, TypedDict

from rivus.adapters.espn.market_data.constant import ESPN_END_GAME_TYPE_TEXT
from rivus.adapters.espn.types import EspnPlay, EspnSummary
from rivus.adapters.polymarket.game_markets.pbp_first_seen_row import PbpFirstSeenRow
from rivus.core.market_data.errors.code import stored_class_name
from rivus.core.prediction_markets.data.constant import FORWARD_PBP_DIRNAME


class PbpPollRecord(TypedDict):
    """One line of ``<game_id>.polls.jsonl``."""

    poll_utc: str
    ok: bool
    plays: int
    new_rows: int
    detail: str


@dataclass(frozen=True)
class PbpLogUpdate:
    """``order`` is ESPN's list order (play ids) after the poll; ``snapshot`` is True when it is
    not merely the previous order plus new plays at the end, so it must be persisted."""

    rows: Tuple[PbpFirstSeenRow, ...]
    order: Tuple[str, ...]
    snapshot: bool


class UnreadableFirstSeenLogError(ValueError):
    """One game's first-seen log has a file of the wrong shape or content.

    A ValueError so a collector that handles many games can skip and count that one game; the
    original error is the ``__cause__``. File-system errors (OSError) and a lock held by another
    process are NOT this error: they are not a property of the data and stay loud.
    """


logger = logging.getLogger(__name__)


def _read_lines(path: Path, repair: bool) -> List[str]:
    if not path.exists():
        return []
    data = path.read_bytes()
    if data and not data.endswith(b"\n"):
        cut = data.rfind(b"\n") + 1
        fragment = data[cut:].decode("utf-8", errors="replace")
        logger.warning(
            "pbp_log_torn_line_dropped path=%s repaired=%s fragment=%r", path, repair, fragment
        )
        if repair:
            with path.open("r+b") as handle:
                handle.truncate(cut)
        data = data[:cut]
    return data.decode("utf-8").splitlines()


def _append(path: Path, lines: Sequence[str]) -> None:
    if not lines:
        return
    with path.open("a", encoding="utf-8") as handle:
        handle.write("".join(f"{line}\n" for line in lines))
        handle.flush()
        os.fsync(handle.fileno())


class PbpFirstSeenLog:
    """The append-only first-seen log of one game. ``writable`` takes the game's flock.

    A file that exists but cannot be read back raises ``UnreadableFirstSeenLogError`` (a
    ValueError) after the flock is released; OSError and a lock held elsewhere propagate as is.
    """

    def __init__(self, root: Path, game_id: str, writable: bool) -> None:
        directory = root / FORWARD_PBP_DIRNAME
        self._game_id = game_id
        self._writable = writable
        self._rows_path = directory / f"{game_id}.jsonl"
        self._order_path = directory / f"{game_id}.order.jsonl"
        self._polls_path = directory / f"{game_id}.polls.jsonl"
        self._lock_handle = None
        if writable:
            directory.mkdir(parents=True, exist_ok=True)
            self._lock_handle = (directory / f"{game_id}.lock").open("a")
            try:
                fcntl.flock(self._lock_handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                self._lock_handle.close()
                raise RuntimeError(
                    f"another process is writing the first-seen log of {game_id} under {root}"
                ) from exc
        self._latest: Dict[str, PbpFirstSeenRow] = {}
        self._rows: List[PbpFirstSeenRow] = []
        self._polls: List[PbpPollRecord] = []
        self._order: List[str] = []
        self._reading = self._rows_path
        try:
            self._load_state(writable)
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            self.close()  # release the flock now, not when the half-built object is collected
            raise UnreadableFirstSeenLogError(
                f"first-seen log file {self._reading.name} of game {game_id} is unreadable: "
                f"{stored_class_name(exc)}: {exc}"
            ) from exc
        except BaseException:
            self.close()
            raise

    def _load_state(self, writable: bool) -> None:
        """Rebuild rows, polls and order from the files; ``_reading`` names the file in progress."""
        self._reading = self._rows_path
        for line in _read_lines(self._rows_path, writable):
            row = PbpFirstSeenRow.from_json(line)
            self._rows.append(row)
            self._latest[row.event_id] = row
        self._reading = self._polls_path
        self._polls = [json.loads(line) for line in _read_lines(self._polls_path, writable)]
        self._reading = self._order_path
        self._order = self._load_order(writable)

    def _load_order(self, repair: bool) -> List[str]:
        snapshots = [json.loads(line) for line in _read_lines(self._order_path, repair)]
        # A snapshot is written BEFORE its rows, so one may describe rows that never (fully)
        # landed: it is valid only if those rows exist and carry every play id it lists.
        valid = [snap for snap in snapshots if self._snapshot_landed(snap)]
        if len(valid) != len(snapshots):
            logger.warning(
                "pbp_order_snapshot_ignored game=%s stale=%d",
                self._game_id,
                len(snapshots) - len(valid),
            )
        order: List[str] = list(valid[-1]["ids"]) if valid else []
        after = self._rows[valid[-1]["rows_logged"] :] if valid else self._rows
        known = set(order)
        for row in after:
            if not row.removed and row.event_id not in known:
                order.append(row.event_id)
                known.add(row.event_id)
        return order

    def _snapshot_landed(self, snapshot: Dict[str, Any]) -> bool:
        logged = snapshot["rows_logged"]
        if logged > len(self._rows):
            return False
        return set(snapshot["ids"]) <= {row.event_id for row in self._rows[:logged]}

    def close(self) -> None:
        if self._lock_handle is not None:
            self._lock_handle.close()
            self._lock_handle = None

    def plan(self, raw_plays: Sequence[EspnPlay], seen_at: datetime) -> PbpLogUpdate:
        """What a poll's payload adds: unseen plays, changed content, plays ESPN dropped or
        re-served, and the list order. Pure."""
        stamp = seen_at.isoformat(timespec="microseconds")
        rows: List[PbpFirstSeenRow] = []
        current_ids: List[str] = []
        for position, play in enumerate(raw_plays):
            previous = self._latest.get(str(play["id"]))
            revision = 0 if previous is None else previous.revision + 1
            row = PbpFirstSeenRow.from_espn_play(self._game_id, play, revision, stamp, position)
            current_ids.append(row.event_id)
            if previous is None or row.content() != previous.content():
                rows.append(row)
        present = set(current_ids)
        for event_id, previous in self._latest.items():
            if event_id not in present and not previous.removed:
                rows.append(previous.as_removed(stamp))
        # Write order: removals first, End Game last, so a partial write can never leave the game
        # "finished" with a removal or a mid-list play still missing.
        rows.sort(
            key=lambda r: 0 if r.removed else (2 if r.type_text == ESPN_END_GAME_TYPE_TEXT else 1)
        )
        prefix_kept = current_ids[: len(self._order)] == self._order
        return PbpLogUpdate(tuple(rows), tuple(current_ids), snapshot=not prefix_kept)

    def new_rows(self, raw_plays: Sequence[EspnPlay], seen_at: datetime) -> List[PbpFirstSeenRow]:
        return list(self.plan(raw_plays, seen_at).rows)

    def append(self, update: PbpLogUpdate, seen_at: datetime) -> None:
        """Crash-consistent: the order snapshot (which states how many rows it is valid for) is
        written BEFORE the rows. A crash in between leaves a snapshot ahead of the rows, which
        ``_load_order`` ignores, and ``finished`` still false, so the next poll redoes the update.
        """
        if not self._writable:
            raise RuntimeError("read-only first-seen log")
        if update.snapshot:
            snapshot = {
                "poll_utc": seen_at.isoformat(timespec="microseconds"),
                "ids": list(update.order),
                "rows_logged": len(self._rows) + len(update.rows),
            }
            _append(self._order_path, [json.dumps(snapshot, sort_keys=True)])
        _append(self._rows_path, [row.to_json() for row in update.rows])
        for row in update.rows:
            self._rows.append(row)
            self._latest[row.event_id] = row
        self._order = list(update.order)

    def record_poll(
        self, seen_at: datetime, ok: bool, plays: int, new_rows: int, detail: str
    ) -> None:
        if not self._writable:
            raise RuntimeError("read-only first-seen log")
        poll: PbpPollRecord = {
            "poll_utc": seen_at.isoformat(timespec="microseconds"),
            "ok": ok,
            "plays": plays,
            "new_rows": new_rows,
            "detail": detail,
        }
        _append(self._polls_path, [json.dumps(poll, sort_keys=True)])
        self._polls.append(poll)

    def rows(self) -> List[PbpFirstSeenRow]:
        """Every logged row in append order (all revisions)."""
        return list(self._rows)

    def polls(self) -> List[PbpPollRecord]:
        return list(self._polls)

    @property
    def finished(self) -> bool:
        """True once the game's End Game play has been logged (and not dropped)."""
        return any(
            r.type_text == ESPN_END_GAME_TYPE_TEXT and not r.removed for r in self._latest.values()
        )

    def latest_rows(self) -> Tuple[PbpFirstSeenRow, ...]:
        """The newest revision of every play ESPN currently lists, in ESPN list order."""
        return tuple(
            self._latest[event_id]
            for event_id in self._order
            if event_id in self._latest and not self._latest[event_id].removed
        )

    def removed_count(self) -> int:
        return sum(1 for r in self._latest.values() if r.removed)

    def as_summary(self) -> EspnSummary:
        """A ``{"plays": [...]}`` payload in ESPN's list order that the existing ESPN parser and
        real-time join accept (the shape of ``EspnHistoricalPbpClient``'s summary cache)."""
        return {"plays": [r.join_play() for r in self.latest_rows()]}
