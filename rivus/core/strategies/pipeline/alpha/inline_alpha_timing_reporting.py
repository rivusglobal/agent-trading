"""``InlineAlphaTimingReporting``: a strategy/family reports its inline alphas' compute time.

Read in one place, :func:`collect_inline_alpha_timings`, checked with ``isinstance`` like
:class:`~rivus.core.strategies.pipeline.signal_frame_skip_reporting.SignalFrameSkipReporting`.
A wrapper that holds a reporting family must forward it; one that does not reports none.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from rivus.core.strategies.pipeline.inline.types import InlineAlphaTiming


@runtime_checkable
class InlineAlphaTimingReporting(Protocol):
    def recorded_inline_alpha_timings(self) -> tuple[InlineAlphaTiming, ...]:
        """Per-alpha compute time this run, in blend order."""
        ...


def collect_inline_alpha_timings(strategy: object) -> tuple[InlineAlphaTiming, ...]:
    """The timings a strategy reports, else ``()``."""
    if isinstance(strategy, InlineAlphaTimingReporting):
        return strategy.recorded_inline_alpha_timings()
    return ()
