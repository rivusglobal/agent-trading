"""The one place a stamp (or an explicit unstamped marker) is attached to a result summary."""

from __future__ import annotations

from typing import MutableMapping

from rivus.core.backtesting.reproducibility.constant import (
    REPRODUCIBILITY_STAMP_SUMMARY_KEY,
    REPRODUCIBILITY_UNSTAMPED_SUMMARY_KEY,
)
from rivus.core.backtesting.reproducibility.stamp import ReproducibilityStamp
from rivus.core.backtesting.reproducibility.types import UnstampedMarker


def attach_stamp_or_marker(
    summary: MutableMapping[str, object],
    stamp_or_marker: ReproducibilityStamp | UnstampedMarker,
) -> None:
    """Write the stamp, or the marker's reason, onto ``summary``; anything else raises."""
    if isinstance(stamp_or_marker, ReproducibilityStamp):
        summary[REPRODUCIBILITY_STAMP_SUMMARY_KEY] = stamp_or_marker.to_dict()
    elif isinstance(stamp_or_marker, UnstampedMarker):
        summary[REPRODUCIBILITY_UNSTAMPED_SUMMARY_KEY] = stamp_or_marker.reason.value
    else:
        raise TypeError(
            "a persisted backtest result needs a ReproducibilityStamp or an UnstampedMarker, "
            f"got {type(stamp_or_marker).__name__}"
        )
