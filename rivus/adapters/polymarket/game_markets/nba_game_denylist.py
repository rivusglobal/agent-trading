"""The ONE owner of the NBA game denylist: its data file and its strict typed loader.

Data file: ``nba_game_denylist.tsv`` beside this module (packaged with the module). A GAME row
denies one game id; a DATE row denies every game whose US/Eastern calendar date equals ``et_date``.
Consumers: ``scripts/produce_nba_bars.py`` (drops the game before producing),
``scripts/audit_nba_games.py``
(explains it), and every offline backtest read (``prediction/data/nba_denylist_guard.py``). Live and
paper
runs do not consult it (a live game cannot be on an outage-night list in
advance).
"""

from __future__ import annotations

import csv
from collections.abc import Sequence
from pathlib import Path

from rivus.core.market_data.constant import (
    NBA_DENYLIST_COLUMNS,
    NBA_DENYLIST_FILENAME,
    NbaDenyKind,
)
from rivus.core.prediction_markets.game_market.nba_denylist_match import ET_DATE as ET_DATE
from rivus.core.prediction_markets.game_market.nba_denylist_match import GAME_ID as GAME_ID
from rivus.core.prediction_markets.game_market.nba_denylist_match import (
    NbaDenylistUnresolvedError as NbaDenylistUnresolvedError,
)
from rivus.core.prediction_markets.game_market.nba_denylist_match import (
    match_denylist as match_denylist,
)
from rivus.core.prediction_markets.game_market.nba_denylist_match import (
    require_game_id as require_game_id,
)
from rivus.core.prediction_markets.game_market.nba_slug import is_game_slug, parse_game_slug
from rivus.core.prediction_markets.game_market.nba_types import NbaDenylistEntry

# Packaged TSV denylist file read via __file__-relative path below.
_WHEEL_PACKAGE_DATA: tuple[str, ...] = (
    "nba_game_denylist.tsv",
)  # == NBA_DENYLIST_FILENAME (AST literal)

_PRIVATE_DENYLIST_FILENAME = "nba_game_denylist_private.tsv"


def resolve_system_denylist_path(data_dir: Path | None = None) -> Path:
    """Return the private sibling denylist when present, else the public file."""
    base = Path(__file__).parent if data_dir is None else data_dir
    private_path = base / _PRIVATE_DENYLIST_FILENAME
    return private_path if private_path.is_file() else base / NBA_DENYLIST_FILENAME


_PRIVATE_DENYLIST_PATH = Path(__file__).parent / _PRIVATE_DENYLIST_FILENAME
SYSTEM_DENYLIST_PATH = resolve_system_denylist_path()


def load_denylist(path: Path) -> tuple[NbaDenylistEntry, ...]:
    """Parse the file (a header-only file is valid and empty); raise ``ValueError`` naming the line
    on any malformed or duplicate row."""
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle, delimiter="\t", quotechar='"')
        header = tuple(next(reader, ()))
        if header != NBA_DENYLIST_COLUMNS:
            raise ValueError(f"{path}: header {header} != {NBA_DENYLIST_COLUMNS}")
        entries: list[NbaDenylistEntry] = []
        for row in reader:
            line = reader.line_num
            if len(row) != len(NBA_DENYLIST_COLUMNS):
                raise ValueError(
                    f"{path}:{line}: {len(row)} fields, expected {len(NBA_DENYLIST_COLUMNS)}"
                )
            kind, game_id, et_date, rule, reason, evidence = row
            entry = NbaDenylistEntry(NbaDenyKind(kind), game_id, et_date, rule, reason, evidence)
            _validate(entry, f"{path}:{line}")
            entries.append(entry)
    keys = [(e.kind, e.game_id, e.et_date) for e in entries]
    if len(set(keys)) != len(keys):
        raise ValueError(f"{path}: duplicate denylist rows")
    return tuple(entries)


def load_nonempty_denylist(path: Path) -> tuple[NbaDenylistEntry, ...]:
    """``load_denylist`` that refuses an empty file (it would silently deny nothing)."""
    entries = load_denylist(path)
    if not entries:
        raise ValueError(
            f"{path}: no denylist rows (an empty denylist would silently deny nothing)"
        )
    return entries


def load_system_denylist() -> tuple[NbaDenylistEntry, ...]:
    """The shipped denylist, non-empty."""
    return load_nonempty_denylist(SYSTEM_DENYLIST_PATH)


def _validate(entry: NbaDenylistEntry, where: str) -> None:
    if not ET_DATE.fullmatch(entry.et_date):
        raise ValueError(f"{where}: et_date {entry.et_date!r} is not YYYY-MM-DD")
    if entry.kind is NbaDenyKind.GAME:
        if is_game_slug(entry.game_id):
            if parse_game_slug(entry.game_id)[2] != entry.et_date:
                raise ValueError(
                    f"{where}: slug {entry.game_id!r} is not on et_date {entry.et_date!r}"
                )
        elif not GAME_ID.fullmatch(entry.game_id):
            raise ValueError(
                f"{where}: GAME row needs a 10-digit game_id or a game slug, got {entry.game_id!r}"
            )
    if entry.kind is NbaDenyKind.DATE and entry.game_id:
        raise ValueError(f"{where}: DATE row must not carry a game_id")
    if not (entry.rule and entry.reason and entry.evidence):
        raise ValueError(f"{where}: rule, reason and evidence are all required")


def write_denylist(path: Path, entries: Sequence[NbaDenylistEntry]) -> None:
    """Write rows in a deterministic order (DATE rows by date, then GAME rows by id)."""
    ordered = sorted(entries, key=lambda e: (e.kind is NbaDenyKind.GAME, e.et_date, e.game_id))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", quotechar='"', lineterminator="\n")
        writer.writerow(NBA_DENYLIST_COLUMNS)
        for e in ordered:
            writer.writerow([e.kind.value, e.game_id, e.et_date, e.rule, e.reason, e.evidence])
