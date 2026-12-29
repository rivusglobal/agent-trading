"""The typed, validated request a ``bar_range_backfill`` run carries."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import StrEnum

from rivus.adapters.okx.bar_range_backfill.constant import (
    BASE_UNIT_CUTOVER_BY_SYMBOL,
    IMMUTABILITY_LAG,
    INSTRUMENT_PATTERN,
    OKX_BARS,
    OKX_SPOT_PREFIX,
    SUPPORTED_FREQUENCY,
    VENUE_OKX,
)


class Mode(StrEnum):
    FILL_MISSING = "fill_missing"
    JOIN_COLUMNS = "join_columns"


class RequestError(ValueError):
    """The request is malformed or unsafe; nothing was fetched or written."""


@dataclass(frozen=True)
class RangeBackfillRequest:
    venue: str
    instruments: tuple[str, ...]
    frequency: str
    start: datetime  # inclusive, UTC, hour-aligned
    end: datetime  # exclusive, UTC, hour-aligned
    mode: Mode
    dry_run: bool
    max_requests: int
    # Stock and commodity perps: an id with no ``BASE_UNIT_CUTOVER_BY_SYMBOL`` row is read and
    # written in base units from inception (the overlap check still aborts on a unit mismatch).
    base_unit_from_inception_instruments: frozenset[str] = frozenset()

    def _validate_instruments(self) -> None:
        if not self.instruments or len(set(self.instruments)) != len(self.instruments):
            raise RequestError("instruments must be a non-empty list without duplicates")
        for instrument in self.instruments:
            if not re.fullmatch(INSTRUMENT_PATTERN, instrument):
                raise RequestError(f"instrument {instrument!r} does not match {INSTRUMENT_PATTERN}")
            if (
                instrument.startswith(OKX_SPOT_PREFIX)
                or instrument in self.base_unit_from_inception_instruments
            ):
                continue
            symbol = instrument.split(":", 1)[1].split("-", 1)[0]
            if symbol not in BASE_UNIT_CUTOVER_BY_SYMBOL:
                raise RequestError(
                    f"{instrument!r} has no measured volume-unit cutover in "
                    f"BASE_UNIT_CUTOVER_BY_SYMBOL; measure it first (runbook)"
                )

    def validate(self, *, now: datetime) -> None:
        if self.venue != VENUE_OKX:
            raise RequestError(f"venue must be {VENUE_OKX!r}, got {self.venue!r}")
        allowed = list(OKX_BARS) if self.mode is Mode.FILL_MISSING else [SUPPORTED_FREQUENCY]
        if self.frequency not in allowed:
            raise RequestError(
                f"{self.mode} frequency must be one of {allowed}, got {self.frequency!r}"
            )
        self._validate_instruments()
        for name, value in (("start", self.start), ("end", self.end)):
            if value.tzinfo is None or value.utcoffset() != timezone.utc.utcoffset(None):
                raise RequestError(f"{name} must be a UTC timestamp, got {value!r}")
            if (value.minute, value.second, value.microsecond) != (0, 0, 0):
                raise RequestError(f"{name} must be hour-aligned, got {value.isoformat()}")
        if self.start >= self.end:
            raise RequestError(
                f"start {self.start.isoformat()} must be before end {self.end.isoformat()}"
            )
        if self.end > now - IMMUTABILITY_LAG:
            raise RequestError(
                f"end {self.end.isoformat()} is inside the {IMMUTABILITY_LAG} immutability lag; "
                f"the cold store never persists bars that recent"
            )
        if self.max_requests < 1:
            raise RequestError("max_requests must be >= 1")
