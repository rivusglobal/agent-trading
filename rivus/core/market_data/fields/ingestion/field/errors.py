"""Errors of ``rivus.core.market_data.fields.ingestion.field``."""

from __future__ import annotations


class FieldProducerFailedError(RuntimeError):
    def __init__(self, field_name: str, failures: int, last_error: str) -> None:
        self.field_name = field_name
        self.failures = failures
        super().__init__(
            f"Producer of {field_name} failed {failures} consecutive decisions (last: "
            f"{last_error}); stopping the engine so the watchdog restarts it."
        )


class FieldProducerLeaseHeldError(RuntimeError):
    def __init__(self, field_name: str, key: str) -> None:
        self.field_name = field_name
        super().__init__(
            f"Field {field_name} is being written by another holder of lease {key!r} (a "
            "running engine that produces it, or a manual backfill). One writer per field: "
            "stop that writer, or wait for its lease to lapse, then retry."
        )
