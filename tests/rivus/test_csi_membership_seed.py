"""The CSI membership seed is a clean monthly series a basket index can answer from."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import pytest

from rivus.core.market_data.baskets.client import BasketClient
from rivus.core.market_data.baskets.index_membership import BasketIndexMembership
from rivus.core.market_data.baskets.types import BasketConstituent, BasketDefinition, BasketSource
from rivus.core.market_data.catalog import seed_data
from rivus.core.market_data.catalog.seed_data import load_csi_membership_seed

needs_csi_membership = pytest.mark.skipif(
    not seed_data._CSI_MEMBERSHIP_CSV.is_file(),
    reason="data file not distributed in the public copy",
)

CSI300_ETF = "ashare_equity:510300.SH"


@needs_csi_membership
def test_each_index_has_one_snapshot_for_every_month_of_the_seed_window() -> None:
    seed = load_csi_membership_seed()

    for code, size in (("300", 300), ("500", 500)):
        months = [s.month for s in seed if s.index_code == code]
        assert months[0] == dt.date(2014, 12, 1) and months[-1] == dt.date(2026, 12, 1)
        assert len(months) == 145
        assert months == sorted({m.replace(day=1) for m in months})
        assert all(
            (b.year, b.month) in ((a.year, a.month + 1), (a.year + 1, 1))
            for a, b in zip(months, months[1:], strict=False)
        )
        # One CSI 500 month in the vendor list is a single name short.
        assert all(abs(len(s.members) - size) <= 1 for s in seed if s.index_code == code)


def test_an_ashare_basket_answers_with_bare_catalog_symbols(tmp_path: Path) -> None:
    client = BasketClient(basket_root=tmp_path / "basket")
    client.ingest_filings(
        (
            BasketDefinition(
                etf_instrument_id=CSI300_ETF,
                period_end=dt.date(2020, 1, 1),
                filed_at=dt.datetime(2020, 1, 1, tzinfo=dt.timezone.utc),
                source=BasketSource.CSI_MONTHLY,
                constituents=tuple(
                    BasketConstituent(f"ashare_equity:{c}", None, None, None)
                    for c in ("600519.SH", "000001.SZ")
                ),
                accession_number="csi_monthly|300|2020-01-01",
            ),
        )
    )

    members = BasketIndexMembership(client, CSI300_ETF).members_at(dt.date(2020, 1, 15))

    assert members == frozenset({"600519", "000001"})
