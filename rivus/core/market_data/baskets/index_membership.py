"""``IndexMembership`` over the ETF basket store.

The only membership caller of ``get_basket`` / ``list_baskets``.
"""

from __future__ import annotations

import datetime as dt

import pandas as pd

from rivus.core.market_data.baskets.client import BasketClient
from rivus.core.market_data.baskets.types import BasketDefinition
from rivus.core.market_data.catalog.canonical import canonical_symbol
from rivus.core.market_data.catalog.index_membership import MembershipSchedule

# The basket store's own instrument-id vocabulary (see ``BasketConstituent``).
_BASKET_ID_PREFIXES = ("us_equity:", "ashare_equity:")


def _canonical_members(definitions: tuple[BasketDefinition, ...]) -> frozenset[str]:
    members: set[str] = set()
    for definition in definitions:
        for constituent in definition.constituents:
            instrument_id = constituent.instrument_id
            if not instrument_id.startswith(_BASKET_ID_PREFIXES):
                raise ValueError(
                    f"basket {definition.accession_number!r} of {definition.etf_instrument_id!r} "
                    f"holds constituent {instrument_id!r} without the "
                    f"{_BASKET_ID_PREFIXES!r} prefix"
                )
            members.add(canonical_symbol(instrument_id))
    return frozenset(members)


class BasketIndexMembership:
    """Members of one basket ETF (e.g. ``us_equity:SPY``), point-in-time."""

    def __init__(self, client: BasketClient, etf_instrument_id: str) -> None:
        self._client = client
        self._etf_instrument_id = etf_instrument_id

    def members_at(self, as_of: dt.date) -> frozenset[str]:
        as_of_ts = pd.Timestamp(as_of, tz="UTC")
        return _canonical_members((self._client.get_basket(self._etf_instrument_id, as_of_ts),))

    def history_start(self) -> dt.date:
        """The earliest date ``members_at`` can answer: the first filing in the store."""
        return self._client.earliest_filed_date(self._etf_instrument_id)

    def schedule(self, start: dt.date, end: dt.date) -> MembershipSchedule:
        """Who :meth:`members_at` reports on each day of ``[start, end]``."""
        by_day: dict[dt.date, frozenset[str]] = {}
        definitions = self._client.list_baskets(self._etf_instrument_id, start, end)
        for definition in sorted(definitions, key=lambda d: (d.filed_at, d.period_end)):
            filed = pd.Timestamp(definition.filed_at).tz_convert("UTC")
            # ``members_at(D)`` sees filings up to D 00:00 UTC, so a later-in-day one starts D+1.
            by_day[max(start, filed.ceil("D").date())] = _canonical_members((definition,))
        return MembershipSchedule.from_snapshots(sorted(by_day.items()))

    def sources(self, start: dt.date, end: dt.date) -> tuple[str, ...]:
        """The vendors of the filings :meth:`schedule` reads."""
        definitions = self._client.list_baskets(self._etf_instrument_id, start, end)
        return tuple(sorted({d.source.value for d in definitions}))

    def members_over(self, start: dt.date, end: dt.date) -> frozenset[str]:
        return _canonical_members(self._client.list_baskets(self._etf_instrument_id, start, end))
