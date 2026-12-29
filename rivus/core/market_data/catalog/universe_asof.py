"""Survivorship-safe universe-as-of resolver.

:func:`universe_asof` keeps only instruments listed and tradeable at ``t``, from listing /
delisting truth on :class:`CanonicalInstrument`, never from vendor data windows
(``earliest_bar`` / ``latest_bar``).

Fail loud: an instrument absent from the catalog or without a listing date raises.

Membership is decided at the single instant ``as_of``: an instrument that delists later in the
window is still returned, and downstream drops it per timestamp by NaN masking once its bars
end. That silent degradation is intentional; do not turn it into a failure.
"""

from __future__ import annotations

import datetime as dt

from rivus.core.market_data.catalog.canonical import CanonicalInstrument
from rivus.core.market_data.catalog.index_membership import IndexMembership
from rivus.core.market_data.catalog.store import CatalogStore


class MissingListingDateError(RuntimeError):
    """Raised when an instrument has no listing date at resolution time.

    Survivorship-safe resolution refuses to assume an instrument was always
    listed; a missing listing date is a hard failure, not a silent default.
    """


def _is_tradeable_at(instrument: CanonicalInstrument, as_of: dt.date) -> bool:
    """Return whether ``instrument`` was listed and not yet delisted at ``as_of``."""
    if instrument.listing_date is None:
        raise MissingListingDateError(
            f"Instrument {instrument.instrument_id!r} has no listing_date; "
            "survivorship-safe universe resolution cannot assume it was always "
            "listed. Seed its exchange listing date in the catalog."
        )
    if as_of < instrument.listing_date:
        return False
    if instrument.delisting_date is not None and as_of > instrument.delisting_date:
        return False
    return True


def universe_asof(
    store: CatalogStore,
    instrument_ids: list[str],
    as_of: dt.date,
    membership: IndexMembership | None,
) -> list[str]:
    """The subset of ``instrument_ids`` listed and tradeable at ``as_of``, order preserved.

    Listing and delisting dates are inclusive. Unknown ids raise :class:`KeyError`, a
    missing listing date :class:`MissingListingDateError`. The only place index
    membership narrows a universe.
    """
    # One batched query (CatalogStore.get_instruments) instead of one
    # get_instrument point read per id -- O(1) round trips instead of O(N) for
    # an N-instrument universe. Parsing stays deferred to per-id access inside
    # get_instruments, so a malformed row for one instrument cannot break
    # resolution of any other instrument in this call.
    instruments = store.get_instruments(instrument_ids)
    resolved: list[str] = []
    for instrument_id in instrument_ids:
        instrument = instruments.get(instrument_id)
        if instrument is None:
            raise KeyError(f"Instrument {instrument_id!r} is not in the catalog")
        if _is_tradeable_at(instrument, as_of):
            resolved.append(instrument_id)
    if membership is None:
        return resolved
    members = membership.members_at(as_of)
    return [instrument_id for instrument_id in resolved if instrument_id in members]


def clamp_window_to_delisting(
    window: tuple[dt.datetime, dt.datetime], delisting_date: dt.date | None
) -> tuple[dt.datetime, dt.datetime] | None:
    """Clamp a UTC bar window to the instrument's last tradeable (delisting) day, inclusive.

    An earlier delisting pulls ``end`` to the END of that day (intraday bars included).
    Returns ``None`` when the window lies wholly after it: skip, do not fetch.
    """
    start, end = window
    if delisting_date is None or delisting_date >= end.date():
        return window
    if delisting_date < start.date():
        return None
    return start, dt.datetime.combine(delisting_date, dt.time.max, tzinfo=dt.timezone.utc)


def clamp_window_to_listing(
    window: tuple[dt.datetime, dt.datetime], listing_date: dt.date | None
) -> tuple[dt.datetime, dt.datetime] | None:
    """Clamp a UTC bar window to the instrument's first tradeable (listing) day, inclusive.

    A later listing pushes ``start`` to the START of that day (00:00 UTC).
    Returns ``None`` when the window lies wholly before it: skip, do not fetch.
    """
    start, end = window
    if listing_date is None or listing_date <= start.date():
        return window
    clamped_start = dt.datetime.combine(listing_date, dt.time.min, tzinfo=dt.timezone.utc)
    if clamped_start >= end:
        return None
    return clamped_start, end
