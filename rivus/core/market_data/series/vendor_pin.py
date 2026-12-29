"""The serving vendor of a generic ``us_equity:SYM`` series: its coverage-ledger pin.

A generic series is served by exactly one vendor, the first in the order of
:func:`serving_vendor_ids` whose bars were written. That fact is the ``vendor`` of the series'
pin in the coverage ledger (``rivus_series``), created once: pinning the same vendor again is a
no-op, pinning a different one raises :class:`SeriesVendorMismatchError`. Only the operator
restore of a delisted name (:mod:`rivus.core.market_data.bars.delisted_restore`) replaces it.

Every shard of a generic series also carries a per-row ``source`` column naming that vendor
(:data:`SERIES_SOURCE_COLUMN`), written by the writer and by the one-off migration.
"""

from __future__ import annotations

from rivus.core.market_data.bar_stream.trade_print_screen import safe_log_text
from rivus.core.market_data.bars.sources.us_equity_bar_source import (
    TIINGO_IEX,
    generic_us_equity_vendor_ids,
    us_equity_instrument_prefixes,
)
from rivus.core.market_data.coverage_ledger import SeriesConvention, SeriesVendorConflictError
from rivus.core.market_data.coverage_ledger_hook import require_coverage_ledger
from rivus.core.market_data.series.errors import SeriesVendorMismatchError
from rivus.core.market_data.series.identity import SeriesId

SERIES_SOURCE_COLUMN = "source"


def read_series_vendor(series: SeriesId) -> str | None:
    """The pinned vendor of ``series``, or None when no writer has pinned it yet."""
    pin = require_coverage_ledger().series(series.coverage_key)
    return None if pin is None else pin.vendor


def serving_vendor_ids(series: SeriesId) -> tuple[str, ...]:
    """Vendor ids a fetch or a stored read of a generic ``us_equity:SYM`` series may use, in order.

    A pinned series is its pinned vendor's id alone. A series with no pin is every vendor in
    live-backfill order, except that daily bars ask Tiingo first. Only a writer pins
    (:func:`pin_series_vendor`), so reads walk until one has written the series.
    """
    symbol = series.instrument_id.partition(":")[2]
    pinned = read_series_vendor(series)
    if pinned is None:
        # An empty symbol ("us_equity:") is not a series the vendors can serve.
        if not symbol:
            return (series.instrument_id,)
        vendor_ids = generic_us_equity_vendor_ids(symbol, frequency=series.frequency)
        if series.frequency != "1d":
            return vendor_ids
        return tuple(sorted(vendor_ids, key=lambda i: i.partition(":")[0] != TIINGO_IEX))
    return (f"{pinned}:{symbol}",)


def check_series_vendor(series: SeriesId, vendor: str) -> str | None:
    """Refuse a write from a vendor other than the one serving ``series``; read-only.

    Returns the pinned vendor when it is ``vendor`` and None when the series has no pin yet.
    Raises :class:`SeriesVendorMismatchError`.
    """
    pinned = read_series_vendor(series)
    if pinned is not None and pinned != vendor:
        raise _mismatch(series, pinned, vendor)
    return pinned


def pin_series_vendor(series: SeriesId, vendor: str) -> None:
    """Pin ``vendor`` as the server of ``series`` once, atomically; never replace a pin.

    The writer calls it BEFORE writing any shard: ``vendor`` is the one that actually returned the
    bars, so a pin without data is harmless. Another writer's pin wins; it is verified, not
    overwritten. Raises :class:`SeriesVendorMismatchError` when that pin names another vendor.
    """
    if vendor not in us_equity_instrument_prefixes():
        raise ValueError(f"unknown US equity vendor {vendor!r}")
    ledger = require_coverage_ledger()
    try:
        ledger.pin(series.coverage_key, vendor, SeriesConvention.VERIFIED)
    except SeriesVendorConflictError:
        pin = ledger.series(series.coverage_key)
        raise _mismatch(series, "none" if pin is None else pin.vendor, vendor) from None


def _mismatch(series: SeriesId, recorded: str, attempted: str) -> SeriesVendorMismatchError:
    return SeriesVendorMismatchError(
        safe_log_text(series.slug),
        safe_log_text(series.frequency),
        safe_log_text(recorded),
        safe_log_text(attempted),
    )
