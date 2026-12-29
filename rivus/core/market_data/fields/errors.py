"""Field-access error vocabulary.

Two distinct failure modes, deliberately different exception types so callers
and reviewers can tell a code bug from a data gap:

- :class:`UnknownFieldError` — the requested field name is not registered: a typo,
  or an external field the strategy reads without declaring it in
  ``required_fields()``. The message lists the registered names.
- :class:`FieldCoverageError` — the field is registered but no data exists for
  the requested instrument. This is a data gap; the message carries a backfill
  hint. Neither path ever fabricates a value for a missing surface.
- :class:`InstrumentNotLoadedError` — the coverage gap of an instrument an evaluation never
  loaded (an undeclared reference, a guessed ticker); it names the references it did load.
"""

from __future__ import annotations

from typing import Iterable


class UnknownFieldError(KeyError):
    """Raised when a requested field name is not in the registry.

    Subclasses ``KeyError`` (a missing key) but always renders its message
    verbatim — including the list of registered field names — rather than the
    ``KeyError`` repr, so the caller sees the actionable field list.
    """

    def __init__(
        self, name: str, registered: list[str], *, undeclared_catalog_field: bool = False
    ) -> None:
        if undeclared_catalog_field:
            self._message = (
                f"Undeclared catalog field {name!r}: {name!r} exists in the field catalog, "
                f"but only bar fields and the external fields the strategy or alpha declares in "
                f"required_fields() are registered and staged. Declare {name!r} in "
                f"required_fields(). Registered fields: {sorted(registered)!r}."
            )
        else:
            self._message = (
                f"Unknown field {name!r}: only bar fields and the external fields the strategy "
                f"or alpha declares in required_fields are registered. If {name!r} is a catalog "
                f"field, declare it in required_fields (a strategy returns it from "
                f"required_fields(); an alpha evaluation lists it in its request) so it is "
                f"registered and staged; otherwise fix the name. "
                f"Registered fields: {sorted(registered)!r}."
            )
        super().__init__(self._message)

    def __str__(self) -> str:
        return self._message


class FieldCoverageError(RuntimeError):
    """Raised when a registered field has no stored data for an instrument.

    The message carries a backfill hint so the operator knows which ingestion
    job to run — a missing surface is never silently filled with a default.
    """

    def __init__(self, name: str, instrument_id: str, backfill_hint: str) -> None:
        self.name = name
        self.instrument_id = instrument_id
        self.backfill_hint = backfill_hint
        message = (
            f"No data for field {name!r} on instrument {instrument_id!r}. "
            f"Backfill hint: {backfill_hint}"
        )
        super().__init__(message)


class InstrumentNotLoadedError(FieldCoverageError):
    """The store cannot serve an instrument the evaluation never loaded (a guessed ticker).

    A ``FieldCoverageError``, so every skip and catch treats it as the same data gap; the message
    adds what the evaluation did load. A member absent at one grid point is not this error.
    """

    def __init__(self, name: str, instrument_id: str, references: Iterable[str]) -> None:
        self.references = sorted(references)
        super().__init__(
            name,
            instrument_id,
            f"{instrument_id!r} is not loaded in this evaluation. Loaded reference instruments "
            "(read with ctx.get_raw_bar_field(<id>, 'close', grid=<its declared frequency>)): "
            f"{self.references!r}. Declare it under the worldview's reference_instruments as a "
            "prefixed id (e.g. okx_perp:BTC-USDT-SWAP) with a frequencies list, or read a loaded "
            "one.",
        )


class MixedCalendarLookbackError(ValueError):
    """A daily lookback whose slots would be different dates for different names of the universe."""
