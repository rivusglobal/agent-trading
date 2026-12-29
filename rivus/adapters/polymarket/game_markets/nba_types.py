"""Small value types and enums of ``rivus.adapters.polymarket.game_markets``."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from enum import Enum
from pathlib import Path
from typing import Sequence, Tuple
from zoneinfo import ZoneInfo

from rivus.adapters.polymarket.game_markets.nba_game_denylist import require_game_id
from rivus.core.market_data.constant import (
    ET_MIDNIGHT_ZONE,
    NBA_INGEST_FREQUENCY_SECONDS,
    NBA_INGEST_GAME_TYPE_VALUES,
    NbaBarDropReason,
)
from rivus.core.prediction_markets.data.nba_schedule_constant import NbaGameType
from rivus.core.prediction_markets.game_market.nba_types import NbaDenylistEntry
from rivus.core.trading.engine.venue.fee_schedule import VenueFeeSchedule


@dataclass(frozen=True)
class NbaBarIngestRequest:
    """An inclusive ET game-date window, the game types in it, and optionally named game ids.

    A drop of a game named in ``game_ids`` fails the run even if it is denylisted.
    """

    start: date
    end: date
    game_types: Tuple[NbaGameType, ...]
    game_ids: Tuple[str, ...]
    frequency_seconds: int = NBA_INGEST_FREQUENCY_SECONDS

    def __post_init__(self) -> None:
        if self.end < self.start:
            raise ValueError(f"end ({self.end}) is before start ({self.start})")
        if not self.game_types:
            raise ValueError("game_types must name at least one game type")
        if len(set(self.game_types)) != len(self.game_types):
            raise ValueError(f"duplicate game types in {[t.value for t in self.game_types]}")
        unsupported = [
            t.value for t in self.game_types if t.value not in NBA_INGEST_GAME_TYPE_VALUES
        ]
        if unsupported:
            raise ValueError(
                f"game types {unsupported} have no Polymarket moneyline market; "
                f"supported: {list(NBA_INGEST_GAME_TYPE_VALUES)}"
            )
        for game_id in self.game_ids:
            require_game_id(game_id, "game_ids")


@dataclass(frozen=True)
class NbaBarProductionRequest:
    """The price parquet and trade-tape directory to read, the bar frequency, the ``denylist``
    applied BEFORE a game is produced, the ``explicit_game_ids`` that restrict the run (empty:
    every covered game) and whether stale output files of denylisted games are deleted."""

    price_data_path: str
    trade_tape_dir: Path
    frequency_seconds: int
    denylist: Sequence[NbaDenylistEntry]
    explicit_game_ids: Sequence[str]
    purge_denylisted: bool


@dataclass(frozen=True)
class NbaDiscoveredGame:
    """The scoreboard fields a live NBA feed needs to start tracking a game."""

    game_id: str
    game_status: int
    home_tricode: str
    away_tricode: str
    game_date: str
    espn_event_id: str | None


@dataclass(frozen=True)
class NbaGameFeeSchedule:
    """``schedule`` is the row in force in the store for the game's condition (its first
    capture of these terms); ``game_date`` is the ET game date ``YYYY-MM-DD``.
    """

    game_id: str
    game_date: str
    schedule: VenueFeeSchedule

    @property
    def captured_after_game(self) -> bool:
        """True unless the schedule was captured on an ET date strictly before the game's: it
        prices the game as an assumption (Gamma reports only the current schedule), not as an
        observation. A game-day capture counts as after, since the game may already be played."""
        captured_on = self.schedule.captured_at.astimezone(ZoneInfo(ET_MIDNIGHT_ZONE)).date()
        return captured_on >= date.fromisoformat(self.game_date)


class NbaQualityInvariant(str, Enum):
    """The data-quality invariants ``nba_game_quality_validator`` enforces per produced game."""

    NO_GAMESTATE_ROWS = "no_gamestate_rows"
    GAMESTATE_BAR_MISALIGNED = "gamestate_bar_misaligned"
    BAR_OUTSIDE_GAME_SPAN = "bar_outside_game_span"
    NEGATIVE_VALUE = "negative_value"
    SCORE_REGRESSED_TO_ZERO = "score_regressed_to_zero"
    SCORE_DECREASES_EXCEEDED = "score_decreases_exceeded"
    ASSIST_COUNTER_DECREASED = "assist_counter_decreased"
    ASSIST_COUNT_MISMATCH = "assist_count_mismatch"
    SETTLEMENT_CONTRADICTS_OUTCOME = "settlement_contradicts_outcome"
    REAL_TIME_OUT_OF_ORDER = "real_time_out_of_order"
    PERIOD_REAL_SPAN_EQUALS_GAME_CLOCK = "period_real_span_equals_game_clock"
    PERIOD_BOUNDARY_CONTRADICTS_REAL_TIME = "period_boundary_contradicts_real_time"
    REAL_TIME_OUTSIDE_GAME_SPAN = "real_time_outside_game_span"
    PERIOD_BREAK_OUT_OF_BOUNDS = "period_break_out_of_bounds"
    # Per-game audit rules: read the price series and the trade
    # tape against the PBP's real-time Q3 span. Detection and refusal only; no repair.
    REAL_TIME_SPAN_EXCEEDS_GAME = "real_time_span_exceeds_game"  # R1
    PRICE_SERIES_MISSES_Q3 = "price_series_misses_q3"  # R2
    PRICE_SERIES_STARTS_AFTER_TIP_OFF = "price_series_starts_after_tip_off"  # R2b
    PRICE_GAP_IN_Q3 = "price_gap_in_q3"  # R3a
    TRADE_TAPE_GAP_IN_Q3 = "trade_tape_gap_in_q3"  # R3b
    PRICE_GAP_HIDES_MOVE_IN_Q3 = "price_gap_hides_move_in_q3"  # R3c
    POST_GAME_PRICE_JUNK = "post_game_price_junk"  # R4
    # PBP classification consistency: the parser's text-derived
    # made/missed class must agree with the score the same row reports.
    PBP_CLASS_CONTRADICTS_SCORE = "pbp_class_contradicts_score"
    # ESPN-only frames: the scoring plays' points must add up to the final running score.
    ESPN_ONLY_FINAL_SCORE_MISMATCH = "espn_only_final_score_mismatch"
    ORIENTATION_CONTRADICTS_PBP = "orientation_contradicts_pbp"


@dataclass(frozen=True)
class NbaBarDrop:
    """A requested game missing from a production run: ``reason`` plus the evidence.

    ``invariants`` names every violated rule of a ``DATA_QUALITY`` drop, empty otherwise.
    """

    game_id: str
    reason: NbaBarDropReason
    detail: str
    invariants: Tuple[NbaQualityInvariant, ...]


@dataclass(frozen=True)
class NbaBarProductionReport:
    """``requested`` games in, ``produced`` (ids in ``produced_game_ids``) with bars out,
    ``dropped`` = the typed difference.

    ``stale_denylisted_keys`` are bar/gamestate/marker keys of denylisted games already in the
    output store (they stay loadable until purged); ``purged`` says they were deleted.
    ``unresolvable_keys`` are keys of other seasons with no stored schedule, which could not be
    checked against the denylist's DATE rows (reported, never skipped silently).
    """

    requested: int
    produced: int
    produced_game_ids: Tuple[str, ...]
    bars: int
    dropped: Tuple[NbaBarDrop, ...]
    stale_denylisted_keys: Tuple[str, ...]
    unresolvable_keys: Tuple[str, ...]
    purged: bool


@dataclass(frozen=True)
class NbaQualityViolation:
    """A violated invariant plus the evidence (counts, first offending timestamps)."""

    invariant: NbaQualityInvariant
    detail: str
