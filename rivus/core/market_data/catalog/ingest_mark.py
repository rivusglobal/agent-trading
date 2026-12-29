"""Operator-written marker that an instrument is ingested into the bar pipeline."""

from __future__ import annotations

from datetime import datetime, timedelta

from pydantic import BaseModel, ConfigDict, field_validator

from rivus.core.market_data.catalog.types import IngestFrequency


class IngestMark(BaseModel):
    model_config = ConfigDict(frozen=True)

    instrument_id: str
    frequencies: frozenset[IngestFrequency]
    marked_by: str
    marked_at: datetime
    reason: str

    @field_validator("instrument_id", "marked_by", "reason")
    @classmethod
    def _non_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must be non-empty")
        return value

    @field_validator("frequencies")
    @classmethod
    def _frequencies_non_empty(
        cls, value: frozenset[IngestFrequency]
    ) -> frozenset[IngestFrequency]:
        if not value:
            raise ValueError("frequencies must be non-empty")
        return value

    @field_validator("marked_at")
    @classmethod
    def _utc(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() != timedelta(0):
            raise ValueError("marked_at must be timezone-aware UTC")
        return value
