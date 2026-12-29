"""Errors of ``rivus.core.market_data.fields.field``."""

from __future__ import annotations

from typing import Tuple

from rivus.core.market_data.fields.field.types import FieldSeriesFailure


class FieldSeriesDivergedError(RuntimeError):
    """The canonical series file is not the one the coverage ledger describes.

    Not retryable: repeating the write meets the same file. Something outside the writer
    replaced, damaged or removed it, so the series needs repair
    (``field_ingestion.cli repair-series``). Nothing was written by the refused call.
    """

    retryable = False

    def __init__(self, field_name: str, instrument_id: str, detail: str) -> None:
        self.field_name = field_name
        self.instrument_id = instrument_id
        self.detail = detail
        super().__init__(
            f"Canonical series {field_name}:{instrument_id} diverged from its ledger identity "
            f"({detail}). Not retryable: the file needs repair; this write changed nothing."
        )


class FieldSeriesError(RuntimeError):
    """A declared external field series failed verification.

    ``failures`` pairs every non-empty :class:`FieldSeriesFailure` with its offending
    entries (``field:instrument`` keys, or field names for
    ``NO_SERIES_FOR_ANY_INSTRUMENT``); ``reasons`` lists the reason codes.
    """

    def __init__(
        self, failures: Tuple[Tuple[FieldSeriesFailure, Tuple[str, ...]], ...], message: str
    ) -> None:
        super().__init__(message)
        self.failures = failures

    @property
    def reasons(self) -> Tuple[FieldSeriesFailure, ...]:
        return tuple(reason for reason, _ in self.failures)


class FieldSeriesWriteContentionError(RuntimeError):
    """A peer writer owns one series: it kept the claim past the wait budget, or it wrote while
    this writer stalled past its own claim.

    ``retryable`` is true: this write did not land and no stored row was changed. Re-running
    the job re-reads whatever the peer wrote and merges onto it.
    """

    retryable = True

    def __init__(self, field_name: str, instrument_id: str, waited_seconds: float) -> None:
        self.field_name = field_name
        self.instrument_id = instrument_id
        self.waited_seconds = waited_seconds
        super().__init__(
            f"Could not write {field_name}:{instrument_id}: a peer writer owned the series "
            f"(after {waited_seconds:g}s). Retryable: this write did not land and no stored "
            "rows were changed."
        )
