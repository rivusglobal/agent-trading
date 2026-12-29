"""``SignalFrameSkipReporting``: a strategy/family reports the instruments it skipped.

Read in one place, :func:`collect_signal_frame_skips`, checked with ``isinstance`` like
:class:`~rivus.core.strategies.pipeline.warmup.ledger_declaring.WarmupLedgerDeclaring`. A
wrapper that holds a reporting family must forward it; one that does not reports none.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from rivus.core.research.analysis.instrument_key import InstrumentSkip


@runtime_checkable
class SignalFrameSkipReporting(Protocol):
    def recorded_signal_frame_skips(self) -> tuple[InstrumentSkip, ...]:
        """Every distinct instrument skip this run."""
        ...


def collect_signal_frame_skips(strategy: object) -> tuple[InstrumentSkip, ...]:
    """The skips a strategy reports, else ``()``."""
    if isinstance(strategy, SignalFrameSkipReporting):
        return strategy.recorded_signal_frame_skips()
    return ()
