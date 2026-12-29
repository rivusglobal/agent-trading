"""InstrumentMeta — static, point-in-time metadata for one instrument.

Carries exchange-truth lifecycle dates plus contract lifetime and sector, the
data a strategy legitimately needs to reason about listing/expiry without
touching any store. All fields are plain data; no methods, no store access.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from rivus.core.market_data.fields.contract_terms import ContractTerms


@dataclass(frozen=True)
class InstrumentMeta:
    """Static metadata for one instrument in a :class:`ResolvedUniverse`.

    ``instrument_id`` is the canonical bare symbol. ``listing_date``/``delisting_date`` are
    the first/last tradeable days (``None``: unknown / still listed). ``market_start`` and
    ``expiry`` are DAY-granularity catalog lifecycle truth (``None``: not applicable;
    perpetual or equity). Never compare them with ``contract.market_start``/``.expiry``,
    which are timezone-aware to the second: ``datetime`` subclasses ``date``, so the
    comparison would silently compare a day to an instant. ``contract`` is ``None`` for
    "not a dated contract", never "unknown".
    """

    instrument_id: str
    listing_date: date | None = None
    delisting_date: date | None = None
    market_start: date | None = None
    expiry: date | None = None
    sector: str | None = None
    contract: ContractTerms | None = None
