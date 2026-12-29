"""A basket store holding one real S&P 500 change: TSLA replaced AIV on 2020-12-21.

The other members are a small constant set, not the whole index.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

from rivus.core.contracts.rivus_constant import SP500_MEMBERSHIP_STORE_ID
from rivus.core.market_data.baskets.client import BasketClient
from rivus.core.market_data.baskets.index_membership import BasketIndexMembership
from rivus.core.market_data.baskets.types import BasketConstituent, BasketDefinition, BasketSource

INDEX_ID = "us_equity:SPY"
CHANGE = dt.date(2020, 12, 21)
JOINER, LEAVER = "us_equity:TSLA", "us_equity:AIV"
# Enough constant members for a residual-IC cross-section (3 names per fitted parameter).
ALWAYS = [
    f"us_equity:{s}"
    for s in "AAPL JPM KO XOM MSFT PG JNJ WMT PEP MRK CVX IBM MCD CAT MMM HD".split()
]


def _snapshot(store_id: str, filed: dt.date, members: list[str]) -> BasketDefinition:
    return BasketDefinition(
        etf_instrument_id=store_id,
        period_end=filed,
        filed_at=dt.datetime.combine(filed, dt.time(12), tzinfo=dt.timezone.utc),
        source=BasketSource.STATIC_CHANGELOG,
        constituents=tuple(BasketConstituent(name, None, None, None) for name in members),
        accession_number=f"test-{filed.isoformat()}",
    )


def index_change_membership(root: Path) -> BasketIndexMembership:
    client = BasketClient(basket_root=root / "basket")
    # A universe over ``INDEX_ID`` reads the S&P 500 store; a direct basket read, the ETF's own.
    for store_id in (INDEX_ID, SP500_MEMBERSHIP_STORE_ID):
        client.ingest_filings(
            (
                _snapshot(store_id, dt.date(2020, 6, 30), [*ALWAYS, LEAVER]),
                # Filed the evening before, so ``CHANGE`` is the first day it is visible.
                _snapshot(store_id, CHANGE - dt.timedelta(days=1), [*ALWAYS, JOINER]),
            )
        )
    return BasketIndexMembership(client, INDEX_ID)
