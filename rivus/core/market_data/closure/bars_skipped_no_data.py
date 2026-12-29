"""The skipped instruments whose bars no vendor had."""

from __future__ import annotations

from typing import Sequence

from rivus.core.market_data.closure.types import SkipCause


def bars_skipped_no_data(skips: Sequence[tuple[str, str]]) -> tuple[str, ...]:
    """Instrument ids of the ``(instrument_id, reason)`` skips whose cause is ``NO_BARS``.

    Every ``NO_BARS`` skip counts, not only ``VendorLacksBarsError``: ``materialize`` maps all
    ``BarEnsureFailedError`` and the empty-history stages to that cause, and a traded name with no
    data is never skipped silently.

    A reason is ``"<cause>: <id> @ <frequency>"`` (``skip_reason``): the cause leads, before the
    first colon.
    """
    return tuple(
        instrument_id
        for instrument_id, reason in skips
        if reason.split(":", 1)[0] == SkipCause.NO_BARS.value
    )
