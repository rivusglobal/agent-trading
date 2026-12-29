"""Errors of ``rivus.core.market_data.series``."""

from __future__ import annotations


class SeriesVendorMismatchError(ValueError):
    """A series is served by exactly one vendor; a write from another vendor is refused.

    Changing the vendor of a series is an explicit rebuild of the whole series, never a side effect
    of a fetch.

    Every argument is log-safe text (``safe_log_text`` output, already quoted): the message and the
    fields reach logs, and a vendor name read from a stored shard or record is untrusted.
    """

    def __init__(self, series_slug: str, frequency: str, recorded: str, attempted: str) -> None:
        super().__init__(
            f"series {series_slug} at {frequency} is served by {recorded}; "
            f"refusing a write from {attempted} (a series never mixes vendors; a scratch or hot "
            "cache holding another or unknown vendor must be cleared or rehydrated from the "
            "migrated cold store)"
        )
        self.series_slug = series_slug
        self.frequency = frequency
        self.recorded = recorded
        self.attempted = attempted
