"""The index basket refuses an ETF it cannot fetch with a typed error."""

from __future__ import annotations

from datetime import date, datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from rivus.adapters.local.storage.local_backend import LocalStorageBackend
from rivus.adapters.sec import basket_publisher
from rivus.adapters.sec.crosswalk_overlay_store import OVERLAY_KEY, OverlayCusipCrosswalkStore
from rivus.adapters.sec.cusip_crosswalk import (
    CusipCrosswalk,
    load_cusip_crosswalk,
)
from rivus.adapters.sec.sp500_membership import SP500_RENAMES
from rivus.core.market_data.bars.ensure.deadline import EnsureDeadline
from rivus.core.market_data.baskets.client import BasketClient
from rivus.core.market_data.baskets.errors import BasketNotOnDemandError
from rivus.core.market_data.baskets.publish_targets import BasketPublishTargets
from rivus.core.market_data.baskets.types import BasketPublishRequest
from rivus.core.market_data.catalog.canonical import (
    US_EQUITY_TICKER_ALIASES,
    canonical_us_equity_ticker,
)
from rivus.core.market_data.catalog.seed_data import load_us_equity_seed
from rivus.core.market_data.index_basket_ensure import ensure_index_basket_covers

needs_crosswalk = pytest.mark.skipif(
    not load_cusip_crosswalk().cusip_to_ticker, reason="the public copy ships no CUSIP rows"
)


def test_an_index_that_is_not_fetched_on_demand_is_refused_by_type() -> None:
    ensurer = MagicMock()
    ensurer.find_stored.return_value = None

    with pytest.raises(BasketNotOnDemandError):
        ensure_index_basket_covers(
            "us_equity:DIA",
            date(2026, 12, 7),
            backend=MagicMock(),
            ensurer=ensurer,
            on_fetched=MagicMock(),
        )


def test_cday_overlay_is_overridden_by_day_and_remapped_on_publish(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("RIVUS_BAR_NO_BACKFILL", raising=False)
    backend = LocalStorageBackend(tmp_path / "cold")
    backend.write_bytes(
        OVERLAY_KEY,
        (
            "cusip,ticker,issuer_name,provenance,date_resolved,verified_via\r\n"
            "999992902,CDAY,Ceridian HCM Holding Inc,polygon,2023-03-01,\r\n"
            "999999999,CDAY,Ceridian Legacy Overlay,polygon,2024-03-01,\r\n"
        ).encode("utf-8"),
    )

    crosswalk = load_cusip_crosswalk(backend)
    assert crosswalk.resolve_cusip_to_instrument_id("999992902") == "us_equity:DAY"
    assert crosswalk.resolve_cusip_to_instrument_id("999999999") == "us_equity:DAY"
    day_cusips = crosswalk.resolve_ticker_to_cusips("DAY")
    assert {"999992902", "999999999"} <= day_cusips
    assert crosswalk.resolve_ticker_to_cusips("CDAY") == day_cusips

    xml_doc_day = (
        "<edgarSubmission><formData><genInfo><repPdDate>2024-03-31</repPdDate></genInfo>"
        "<invstOrSecs>"
        "<invstOrSec><name>Dayforce</name><cusip>999992902</cusip><assetCat>EC</assetCat>"
        "<pctVal>0.5</pctVal><balance>100</balance><valUSD>6500</valUSD></invstOrSec>"
        "</invstOrSecs></formData></edgarSubmission>"
    )
    xml_doc_overlay = (
        "<edgarSubmission><formData><genInfo><repPdDate>2024-06-30</repPdDate></genInfo>"
        "<invstOrSecs>"
        "<invstOrSec><name>Legacy</name><cusip>999999999</cusip><assetCat>EC</assetCat>"
        "<pctVal>0.5</pctVal><balance>100</balance><valUSD>6500</valUSD></invstOrSec>"
        "</invstOrSecs></formData></edgarSubmission>"
    )
    docs_by_accession = {
        "0001752724-24-000001": xml_doc_day,
        "0001752724-24-000002": xml_doc_overlay,
    }
    monkeypatch.setattr(
        basket_publisher,
        "list_nport_filings",
        lambda *_args, **_kwargs: [
            ("0001752724-24-000001", date(2024, 5, 29)),
            ("0001752724-24-000002", date(2024, 8, 29)),
        ],
    )
    monkeypatch.setattr(
        basket_publisher,
        "fetch_nport_primary_doc",
        lambda _etf, accession, _deadline: docs_by_accession[accession],
    )
    client = BasketClient(basket_root=tmp_path / "hot")
    basket_publisher.publish_basket(
        BasketPublishRequest(
            etf_instrument_id="us_equity:SPY",
            start=date(2024, 5, 1),
            end=date(2024, 9, 1),
            today=date(2024, 9, 1),
            deadline=EnsureDeadline.after(30.0),
        ),
        BasketPublishTargets(client=client, backend=backend),
    )

    first = client.get_basket("us_equity:SPY", datetime(2024, 6, 1, tzinfo=timezone.utc))
    second = client.get_basket("us_equity:SPY", datetime(2024, 9, 1, tzinfo=timezone.utc))
    assert {c.instrument_id for c in first.constituents} == {"us_equity:DAY"}
    assert {c.instrument_id for c in second.constituents} == {"us_equity:DAY"}


@needs_crosswalk
def test_canonical_us_equity_ticker_aliases_are_idempotent_and_backed_by_catalog(
    tmp_path: Path,
) -> None:
    assert canonical_us_equity_ticker("CDAY") == "DAY"
    assert canonical_us_equity_ticker(" CDAY ") == "DAY"
    assert canonical_us_equity_ticker("BRK.B") == "BRK-B"

    seed_symbols = {entry.symbol for entry in load_us_equity_seed()}
    rename_pairs = {(rename.old, rename.new) for rename in SP500_RENAMES}
    for alias, target in US_EQUITY_TICKER_ALIASES.items():
        assert canonical_us_equity_ticker(alias) == target
        assert canonical_us_equity_ticker(target) == target
        assert target in seed_symbols
        assert (alias, target) in rename_pairs

    direct = CusipCrosswalk(
        cusip_to_ticker={"999999999": "CDAY"},
        ticker_to_cusips={"DAY": frozenset({"999999999"})},
    )
    assert direct.resolve_cusip_to_instrument_id("999999999") == "us_equity:DAY"
    assert direct.resolve_ticker_to_cusips("CDAY") == frozenset({"999999999"})

    backend = LocalStorageBackend(tmp_path / "overlay")
    store = OverlayCusipCrosswalkStore(backend)
    store.add_resolved(
        {"999999999": "CDAY", "999991904": "BRK.B"},
        date_resolved=date(2024, 3, 1),
    )
    reloaded = OverlayCusipCrosswalkStore(backend)
    assert reloaded.resolve("999999999") == "DAY"
    assert reloaded.resolve("999991904") == "BRK-B"
