"""Bar-count embargo rules shared by the ML trainer and the user-split guard."""

from __future__ import annotations


def required_embargo_bars(label_horizon_bars: int, entry_lag_bars: int) -> int:
    """Bars between the label time and the last price the label reads, at least 1."""
    return max(1, int(label_horizon_bars) + int(entry_lag_bars))


def declared_entry_lag_bars(declared: int | None) -> int:
    """A user label's declared entry lag. No declaration is an error, never a silent 0."""
    if declared is None:
        raise ValueError(
            "a user label calculator must declare entry_lag_bars "
            "(0 for close-to-close, 1 for next-open)"
        )
    if int(declared) != declared:
        raise ValueError(f"entry_lag_bars must be a whole number of bars, got {declared!r}")
    if int(declared) < 0:
        raise ValueError("entry_lag_bars must be >= 0")
    return int(declared)
