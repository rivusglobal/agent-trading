"""Small value types and enums of ``rivus.core.market_data.fields.ingestion.request``."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from enum import StrEnum

from rivus.core.market_data.fields.ingestion.constant import FIELD_INGESTION_PACED_RUN_HOURS


@dataclass(frozen=True)
class RequestBudget:
    """How many requests one DAILY run may spend on a source, and how fast.

    ``run_cap`` is the smaller of the daily budget and what the hourly cap allows
    inside the run's time allowance, so the daily number cannot overrun the hourly
    one. ``canary_requests`` is the whole budget until a scoped series reaches
    ``canary_proof_before`` (see ``ingestion_plan``); ``refresh_every_days`` rotates
    already-seeded names through the budget.
    """

    canary_requests: int
    daily_requests: int
    max_requests_per_hour: int
    max_requests_per_day: int
    refresh_every_days: int
    canary_proof_before: date
    canary_proof_min_names: int
    canary_excluded: frozenset[str]

    def __post_init__(self) -> None:
        for name in (
            "canary_requests",
            "daily_requests",
            "max_requests_per_hour",
            "max_requests_per_day",
            "refresh_every_days",
            "canary_proof_min_names",
        ):
            if getattr(self, name) < 1:
                raise ValueError(f"RequestBudget.{name} must be >= 1")
        if self.canary_requests > self.run_cap:
            raise ValueError("RequestBudget.canary_requests exceeds the per-run cap")

    @property
    def run_cap(self) -> int:
        return min(
            self.daily_requests,
            self.max_requests_per_day,
            self.max_requests_per_hour * FIELD_INGESTION_PACED_RUN_HOURS,
        )

    @property
    def min_interval_seconds(self) -> float:
        return 3600.0 / self.max_requests_per_hour


class RequestKey(StrEnum):
    """The vocabulary of ``IngestionRequest.instruments`` a source's ``run`` accepts.

    ``CATALOG_INSTRUMENT`` — catalog instrument ids; field prewarm may dispatch it.
    ``SOURCE_OWNED`` — the source's own keys (e.g. followed wallet addresses); prewarm
    never dispatches it and instead verifies its stored series exist.
    """

    CATALOG_INSTRUMENT = "catalog_instrument"
    SOURCE_OWNED = "source_owned"
