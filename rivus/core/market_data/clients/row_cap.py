"""A vendor answer at its row cap is truncated, never complete."""

from __future__ import annotations


class VendorRowCapError(ValueError):
    pass


def require_below_row_cap(vendor: str, instrument_id: str, rows: int, cap: int) -> None:
    """Raise when ``rows`` reached the vendor's single-answer ``cap``.

    A vendor that answers at its cap has silently dropped rows (the oldest or the newest), so the
    window it returned is not the window asked for; the caller must ask a narrower span.
    """
    if rows >= cap:
        raise VendorRowCapError(
            f"{vendor} answered {rows} rows for {instrument_id!r}, its cap of {cap}: "
            "the window is truncated; request a shorter span"
        )
