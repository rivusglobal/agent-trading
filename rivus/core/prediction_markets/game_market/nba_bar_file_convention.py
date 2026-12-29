"""``NBA_BAR_MARKER``: the convention marker (bar stamp convention PLUS content version) of
per-game NBA bar and gamestate files.

A file carrying any other marker is refused by name and must be re-produced through the NBA
bar ensure step; earlier files with the bare content marker are valid. Bump it whenever the
produced content changes (parser, time keying, sidecar columns). Refused older versions had:
0-0 scores on non-scoring events, zero assists, "MISS" substring free-throw misreads,
game-clock-synthesized stamps that ran ahead of prices (their backtest results are invalid),
stale non-play scores, no cumulative free-throw columns, or a baked-in publication delay
(``+nba-pub-delay-<N>s-1``). Files are raw: feed lag is a backtest parameter.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Optional

from rivus.core.market_data.bars.timestamp_convention import (
    BAR_TIMESTAMP_CONVENTION_VERSION,
    BarTimestampConventionError,
    read_convention,
    read_convention_file,
    stamped_parquet_bytes,
)

if TYPE_CHECKING:
    import pandas as pd

    from rivus.core.infra.storage.base import StorageBackend

#: Written by every NBA producer/stager and required by every NBA reader. Bump the suffix
#: whenever the content of the produced files changes under an unchanged stamp convention.
NBA_BAR_MARKER = (
    f"{BAR_TIMESTAMP_CONVENTION_VERSION}+nba-score-carry-1+nba-assist-1+nba-ft-word-1"
    "+nba-real-time-1+nba-nonplay-score-1+nba-tape-combined-1+nba-ft-counts-1+nba-taker-split-1"
)


_SOURCE_VERSION_KEY = b"rivus.bar_source_version"

NBA_BAR_REMEDY = (
    "Delete this file and its _gamestate sibling (every cadence of the game), re-cache the PBP "
    "with real event times (scripts/recache_nba_pbp_real_time.py) and re-produce through the "
    "NBA bar ensure step; see docs/strategies/q3_finals_backtest_runbook.md."
)


class NbaBarFileConventionError(BarTimestampConventionError):
    """An NBA bar/gamestate file has no marker or the wrong bar-timestamp convention."""

    def __init__(self, artifact: str, found: Optional[str]) -> None:
        self.artifact = artifact
        self.found = found
        held = "no bar timestamp convention marker" if found is None else f"convention {found!r}"
        super().__init__(
            f"NBA bar file {artifact} carries {held}; expected "
            f"{NBA_BAR_MARKER!r} (bars at bucket start, gamestate at the bar's close holding only "
            f"events that had really happened by then, scores carried forward between scoring "
            f"plays, assists tallied from the description token). It predates the score "
            f"carry-forward fix, the assist fix, the free-throw fix, the real-time fix (its "
            f"state was keyed to a synthesized stamp minutes behind real time), the non-play-score "
            f"fix (stale scores of Instant Replay and period rows), the combined trade tape "
            f"(its volume counted the YES-token taker trades only, ~2.1x too low), the free "
            f"throws made/attempted columns (home_ftm/away_ftm/home_fta/away_fta are absent) "
            f"the taker split (it has no buy_volume/sell_volume columns), or it carries a baked-in "
            "publication delay (+nba-pub-delay-<N>s: its bar set was "
            f"shifted by N seconds; the feed delay is a backtest parameter and bars are raw) "
            f"and is stale. {NBA_BAR_REMEDY}"
        )


def _ensure_current(found: Optional[str], artifact: str) -> None:
    if found != NBA_BAR_MARKER:
        raise NbaBarFileConventionError(artifact, found)


def ensure_nba_data_marker(data: bytes, artifact: str) -> None:
    """Refuse the parquet ``data`` unless it carries the current NBA marker in its metadata."""
    _ensure_current(read_convention(data, ".parquet"), artifact)


def nba_backend_marker_is_current(backend: "StorageBackend", key: str) -> bool:
    """True when the backend object ``key``'s own metadata carries the current marker."""
    return read_convention(backend.read_bytes(key), ".parquet") == NBA_BAR_MARKER


def ensure_nba_local_marker(path: Path) -> None:
    """Refuse the staged local file ``path`` unless its own metadata carries the current marker."""
    _ensure_current(read_convention_file(path), str(path))


def nba_parquet_bytes(frame: "pd.DataFrame", source_version: Optional[str] = None) -> bytes:
    """Parquet bytes of an NBA bar/gamestate ``frame`` stamped with :data:`NBA_BAR_MARKER`,
    plus the price ``source_version`` when the producer knows it."""
    data = stamped_parquet_bytes(frame, NBA_BAR_MARKER)
    if source_version is None:
        return data
    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pq.read_table(pa.BufferReader(data))
    metadata = {**table.schema.metadata, _SOURCE_VERSION_KEY: source_version.encode()}
    buffer = pa.BufferOutputStream()
    pq.write_table(table.replace_schema_metadata(metadata), buffer)
    return buffer.getvalue().to_pybytes()
