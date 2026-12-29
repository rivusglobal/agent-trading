"""What an instrument-registration hook decided about one instrument."""

from __future__ import annotations

from enum import StrEnum


class InstrumentActivation(StrEnum):
    """``ACTIVATED``: the hook is done with this instrument for the engine's life.
    ``DEFERRED``: not ready yet (e.g. its venue holding could not be read); the
    engine keeps running and calls the hook again on the instrument's next
    registration, so the hook owns any backoff."""

    ACTIVATED = "activated"
    DEFERRED = "deferred"
