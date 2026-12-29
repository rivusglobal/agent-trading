"""An engine's held-position marks and unpriced-skip total, as published to status.json."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Mapping, TypedDict

from rivus.core.infra.storage.block_field import enum_value, require_mapping, stored_text
from rivus.core.trading.engine.constant import (
    ENGINE_MARK_TEXT_MAX_CHARS,
    ENGINE_MARKS_MAX_COUNT,
    ENGINE_MARKS_MAX_POSITIONS,
)
from rivus.core.trading.engine.held_mark import HeldMark
from rivus.core.trading.engine.market.mark_types import MarkSource


class HeldMarkStatus(TypedDict):
    instrument_id: str
    source: str
    as_of: str | None


class EngineMarksStatus(TypedDict):
    """The ``engine_marks`` block of a runtime status payload."""

    held_count: int
    unpriced_skips: int
    marks: list[HeldMarkStatus]


@dataclass(frozen=True)
class EngineMarkSnapshot:
    """``held_count`` is the true number of held positions; ``marks`` is capped at the producer
    (unpriced first). ``unpriced_skips`` is ``TradingEngine._unpriced_skips``."""

    held_count: int
    marks: tuple[HeldMark, ...]
    unpriced_skips: int

    def to_status(self) -> EngineMarksStatus:
        """The JSON boundary shape written to status.json."""
        return {
            "held_count": self.held_count,
            "unpriced_skips": self.unpriced_skips,
            "marks": [
                {
                    "instrument_id": mark.instrument_id,
                    "source": mark.source.value,
                    "as_of": None if mark.as_of is None else mark.as_of.isoformat(),
                }
                for mark in self.marks
            ],
        }

    @classmethod
    def from_status(cls, value: Mapping[str, object]) -> EngineMarkSnapshot:
        """Strict parse of the child-written shape: raises ``ValueError``, ``KeyError`` or
        ``TypeError`` on an unknown source, an out-of-range count or an over-long text."""
        held_count, skips = value["held_count"], value["unpriced_skips"]
        if type(held_count) is not int or type(skips) is not int:
            raise ValueError("count is not a bounded non-negative int")
        if not all(0 <= count <= ENGINE_MARKS_MAX_COUNT for count in (held_count, skips)):
            raise ValueError("count is not a bounded non-negative int")
        raw_marks = value["marks"]
        if not isinstance(raw_marks, list) or len(raw_marks) > min(
            held_count, ENGINE_MARKS_MAX_POSITIONS
        ):
            raise ValueError("marks is not a list within held_count and the position cap")
        marks = []
        for raw in raw_marks:
            entry = require_mapping(raw, "marks")
            instrument_id, as_of = entry["instrument_id"], entry["as_of"]
            if (
                not isinstance(instrument_id, str)
                or len(instrument_id) > ENGINE_MARK_TEXT_MAX_CHARS
            ):
                raise ValueError("instrument_id is not a bounded string")
            parsed = None
            if as_of is not None:
                parsed = datetime.fromisoformat(stored_text(as_of))
                if parsed.tzinfo is None:
                    raise ValueError("as_of must be timezone-aware")
            marks.append(HeldMark(instrument_id, enum_value(MarkSource)(entry["source"]), parsed))
        if len({mark.instrument_id for mark in marks}) != len(marks):
            raise ValueError("marks lists an instrument more than once")
        return cls(held_count, tuple(marks), skips)
