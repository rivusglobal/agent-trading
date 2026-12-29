"""Small value types and enums of ``rivus.core.research.features``."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Mapping


@dataclass(frozen=True)
class AdmissionWindow:
    """The ``[start, end]`` span and bar frequency a request wants evaluated."""

    start: datetime
    end: datetime
    frequency: str


class IcEvidenceStatus(StrEnum):
    """Outcome of one ``AlphaIcRunner.run`` with respect to IC evidence.

    Only ``VALID`` can ever be accepted. A real IC of ``0.0`` is ``VALID`` with
    ``peak_ic == 0.0``; the other members mean no IC was measured at the
    declared gate horizon and are never a pass.
    """

    VALID = "valid"
    #: ``compute()`` ran on at least ``MIN_TIMESTAMPS`` sufficient cross-sections
    #: and scored nothing at any of them, with no nameable declaration defect
    #: (a legitimately sparse / event-gated family). A completed evaluation with
    #: no evidence -- a normal rejection, not a compute failure.
    FAMILY_ABSTAINED = "family_abstained"
    #: The data could not support an evaluation (too few instruments, bars or
    #: timestamps). An infrastructure/data signal -- the CLI keeps failing loudly
    #: so a universe-wide data fault is never persisted as a per-hypothesis
    #: rejection.
    DATA_STARVED = "data_starved"
    #: Scores existed but no IC was measurable at the declared gate horizon,
    #: and it is not attributable to the alpha: either usable scores existed
    #: (so the FORWARD-RETURN side failed -- a window shorter than the horizon,
    #: a gap-dropped grid) or the data was too thin to judge. A config/data
    #: fault, so it keeps failing.
    NO_GATE_HORIZON_IC = "no_gate_horizon_ic"
    #: ``compute()`` returned scores on sufficient data, but no timestamp had
    #: enough finite, non-constant scores for a rank IC (all-NaN / inf /
    #: constant output). The alpha's own outcome -- an abstention persisted as
    #: a rejection, with the counts in ``score_usability``
    #: (:class:`~rivus.core.research.features.score_usability.ScoreUsability`).
    NO_USABLE_SCORES = "no_usable_scores"


#: Statuses the eval CLI persists as a completed, rejected result when every
#: metric is None. ``VALID`` (invariant breach) and ``DATA_STARVED`` are absent
#: on purpose: they keep failing the job loudly.
PERSISTED_WITHOUT_IC: frozenset[IcEvidenceStatus] = frozenset(
    {IcEvidenceStatus.FAMILY_ABSTAINED, IcEvidenceStatus.NO_USABLE_SCORES}
)


@dataclass(frozen=True)
class LiveBackfillCandidateFailure:
    """The facts read off a candidate's exception inside the failure boundary.

    ``message`` is already redacted; ``label`` is the exception type and HTTP status.
    """

    error_type: str
    message: str
    label: str
    source_not_implemented: bool
    symbol_rejected: bool
    transient: bool
    rate_limited: bool
    retry_after_seconds: float | None
    unknown_symbol: bool
    access_denied: bool


@dataclass(frozen=True)
class LiveBackfillRequest:
    """``start=None`` means the default full-lookback window ending at ``end``. See
    :func:`rivus.core.market_data.bars.provider._fetch_live_backfill_bars_with_retry`.
    """

    instrument_id: str
    frequency: str
    end: datetime
    start: datetime | None


@dataclass(frozen=True)
class MetricSessionWindow:
    """``period`` (``is``/``oos``/``full``) and the ``[start, end]`` it covers."""

    period: str
    start: datetime
    end: datetime


@dataclass(frozen=True)
class PanelCounts:
    """Instrument, evaluation-timestamp and per-instrument bar counts of one evaluated panel."""

    n_instruments: int
    n_evaluation_timestamps: int
    n_bars_per_instrument: Mapping[str, int]


@dataclass(frozen=True)
class StoredBarSeries:
    instrument_id: str
    frequency: str
    bar_root: Path
