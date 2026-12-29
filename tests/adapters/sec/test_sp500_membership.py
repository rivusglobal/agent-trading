"""Publishing the S&P 500 list answers ``us_equity:SPY`` membership point-in-time from 2013."""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest

from rivus.adapters.local.storage.local_backend import LocalStorageBackend
from rivus.adapters.sec import basket_job
from rivus.adapters.sec import sp500_membership as membership
from rivus.core.contracts.rivus_constant import SP500_MEMBERSHIP_STORE_ID
from rivus.core.market_data import paths
from rivus.core.market_data.baskets.client import BasketClient
from rivus.core.market_data.baskets.errors import (
    BasketCoverageUnavailableError,
    BasketNotOnDemandError,
)
from rivus.core.market_data.baskets.index_membership import BasketIndexMembership
from rivus.core.market_data.hooks.live_fetch_hook import BAR_NO_BACKFILL_ENV, EgressDeniedError
from rivus.core.market_data.index_basket_ensure import ensure_index_basket_covers

# Real upstream rows (MIT, (c) Farrell J. Aultman) plus filler to reach the index's size.
_REAL = """FB,2013-12-23,2022-06-09
META,2022-06-09,
AIV,2003-03-14,2020-12-21
TSLA,2020-12-21,
STI,1996-01-02,2019-12-09
BF.B,1996-01-02,
"""


def _list(extra: str = "") -> str:
    filler = "".join(f"X{n},1996-01-02,\n" for n in range(500))
    return "ticker,start_date,end_date\n" + _REAL + filler + extra


def _ensure(as_of: dt.date) -> None:
    ensure_index_basket_covers(
        SP500_MEMBERSHIP_STORE_ID,
        as_of,
        backend=MagicMock(),
        ensurer=MagicMock(),
        on_fetched=MagicMock(),
    )


@pytest.fixture
def publish(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("RIVUS_DATA_ROOT", str(tmp_path))
    monkeypatch.setattr(paths, "s3_bucket_configured", lambda: False)

    def run(text: str) -> BasketIndexMembership:
        monkeypatch.setattr(membership.requests, "get", lambda *_, **__: MagicMock(text=text))
        membership.publish_sp500_membership(BasketClient(), LocalStorageBackend(tmp_path / "cold"))
        return BasketIndexMembership(BasketClient(), SP500_MEMBERSHIP_STORE_ID)

    return run


def test_members_are_point_in_time_under_todays_identity(publish) -> None:
    index = publish(_list())

    before, after = index.members_at(dt.date(2019, 1, 1)), index.members_at(dt.date(2020, 12, 21))

    assert index.history_start() == dt.date(2013, 1, 1)
    assert {"META", "AIV", "BF-B", "STI-DELISTED"} <= before
    assert not {"FB", "TSLA", "STI"} & before
    assert {"META", "TSLA"} <= after and not {"AIV", "STI-DELISTED"} & after
    assert "AIV" in index.members_at(dt.date(2020, 12, 20))


def test_a_later_publish_replaces_history_with_upstreams_correction(publish) -> None:
    publish(_list())

    index = publish(_list().replace("AIV,2003-03-14,2020-12-21", "AIV,2003-03-14,2020-06-01"))

    assert "AIV" not in index.members_at(dt.date(2020, 7, 1))


def test_a_truncated_list_is_refused_and_writes_nothing(publish, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="distinct members"):
        publish("ticker,start_date,end_date\n" + _REAL)

    assert not (tmp_path / "cold" / "basket").exists()


def test_ensuring_spy_answers_from_the_published_list_only(publish) -> None:
    with pytest.raises(BasketNotOnDemandError):
        _ensure(dt.date(2024, 1, 2))

    publish(_list())

    _ensure(dt.date(2013, 1, 1))
    with pytest.raises(BasketCoverageUnavailableError):
        _ensure(dt.date(2012, 12, 31))


def test_a_rename_leaves_alone_the_old_ticker_held_from_the_rename_day() -> None:
    assert membership.current_ticker("FB", dt.date(2022, 6, 8)) == "META"
    assert membership.current_ticker("FB", dt.date(2022, 6, 9)) == "FB"


def test_share_classes_are_stored_under_dashed_instrument_ids(publish) -> None:
    publish(_list())

    stored = BasketClient().get_basket(SP500_MEMBERSHIP_STORE_ID, dt.datetime(2013, 1, 2))

    ids = {c.instrument_id for c in stored.constituents}
    assert "us_equity:BF-B" in ids and "us_equity:BF.B" not in ids


def test_two_rows_for_one_company_on_one_day_are_refused(publish) -> None:
    with pytest.raises(ValueError, match="505 rows, 504 distinct members"):
        publish(_list("META,1996-01-02,2022-06-09\n"))


def test_a_process_without_egress_neither_fetches_nor_publishes(
    publish, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(BAR_NO_BACKFILL_ENV, "1")

    with pytest.raises(EgressDeniedError):
        publish(_list())

    assert not (tmp_path / "cold").exists()


def test_each_published_source_file_is_kept(publish, tmp_path: Path) -> None:
    corrected = _list().replace("AIV,2003-03-14,2020-12-21", "AIV,2003-03-14,2020-06-01")

    publish(_list())
    publish(corrected)

    kept = (tmp_path / "cold" / "basket" / "sp500_source").glob("*.csv")
    assert sorted(f.read_text() for f in kept) == sorted([_list(), corrected])


def test_the_daily_run_publishes_the_list_even_when_nport_fails(
    publish, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(membership.requests, "get", lambda *_, **__: MagicMock(text=_list()))
    backend = LocalStorageBackend(tmp_path / "cold")
    monkeypatch.setattr(basket_job, "get_storage_backend", lambda: backend)
    monkeypatch.setattr(basket_job, "publish_basket", MagicMock(side_effect=RuntimeError("edgar")))
    request = MagicMock(instruments=("SPY",), window=(dt.date(2026, 1, 1), dt.date(2026, 2, 1)))

    with pytest.raises(RuntimeError, match="edgar"):
        basket_job.run_source(request, MagicMock())

    index = BasketIndexMembership(BasketClient(), SP500_MEMBERSHIP_STORE_ID)
    assert "TSLA" in index.members_at(dt.date(2021, 1, 4))


def test_the_list_reaches_the_cold_store(publish, tmp_path: Path) -> None:
    publish(_list())

    cold = pd.read_parquet(tmp_path / "cold" / "basket" / "index_SP500.parquet")

    assert "us_equity:TSLA" in set(cold["instrument_id"])


def _four_col_list() -> str:
    four_col_rows = (
        'FB,"Meta Platforms, Inc.",2013-12-23,2022-06-09\n'
        'META,"Acme, Inc.",2022-06-09,\n'
        'AIV,"Apartment Investment, & Mgmt",2003-03-14,2020-12-21\n'
        'TSLA,"Tesla, Inc.",2020-12-21,\n'
        'STI,"SunTrust Banks, Inc.",1996-01-02,2019-12-09\n'
        'BF.B,"Brown-Forman, Corp.",1996-01-02,\n'
        + "".join(f'X{n},"Filler {n}, LLC",1996-01-02,\n' for n in range(500))
    )
    return "ticker,company,start_date,end_date\n" + four_col_rows


def test_publish_fetches_renamed_upstream_intervals_csv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RIVUS_DATA_ROOT", str(tmp_path))
    monkeypatch.setattr(paths, "s3_bucket_configured", lambda: False)
    requested_urls: list[str] = []

    def fake_get(url: str, *, timeout: float) -> MagicMock:
        assert timeout > 0
        requested_urls.append(url)
        return MagicMock(text=_four_col_list())

    monkeypatch.setattr(membership.requests, "get", fake_get)
    membership.publish_sp500_membership(BasketClient(), LocalStorageBackend(tmp_path / "cold"))

    assert requested_urls == [
        "https://raw.githubusercontent.com/fja05680/sp500/master/S%26P%20500%20Ticker%20Intervals.csv"
    ]
    index = BasketIndexMembership(BasketClient(), SP500_MEMBERSHIP_STORE_ID)
    assert {"META", "TSLA", "BF-B"} <= index.members_at(dt.date(2020, 12, 21))


def test_four_column_and_reordered_headers_match_legacy_three_column_definitions() -> None:
    expected = membership.sp500_definitions(_list())
    four_col = _four_col_list()
    reordered = (
        "end_date,company,ticker,start_date\n"
        '2022-06-09,"Meta Platforms, Inc.",FB,2013-12-23\n'
        ',"Acme, Inc.",META,2022-06-09\n'
        '2020-12-21,"Apartment Investment, & Mgmt",AIV,2003-03-14\n'
        ',"Tesla, Inc.",TSLA,2020-12-21\n'
        '2019-12-09,"SunTrust Banks, Inc.",STI,1996-01-02\n'
        ',"Brown-Forman, Corp.",BF.B,1996-01-02\n'
        + "".join(f',"Filler {n}, LLC",X{n},1996-01-02\n' for n in range(500))
    )

    assert membership.sp500_definitions(four_col) == expected
    assert membership.sp500_definitions(reordered) == expected


@pytest.mark.parametrize(
    ("csv_text", "missing_col"),
    [
        ("", "ticker"),
        ("ticker,company,start_date\nAA,Alcoa Inc.,2002-12-31\n", "end_date"),
        ("ticker,company,end_date\nAA,Alcoa Inc.,2016-11-01\n", "start_date"),
        ("symbol,company,start_date,end_date\nAA,Alcoa Inc.,2002-12-31,2016-11-01\n", "ticker"),
    ],
)
def test_missing_required_column_or_empty_csv_raises_value_error(
    csv_text: str, missing_col: str
) -> None:
    with pytest.raises(ValueError, match=missing_col):
        membership.sp500_definitions(csv_text)


@pytest.mark.parametrize(
    ("ticker", "as_of", "identity"),
    [
        # Ticker changes, at the dates SEC's former-name records give.
        ("MHP", dt.date(2013, 1, 2), "SPGI"),
        ("PCLN", dt.date(2018, 2, 26), "BKNG"),
        ("SIVB", dt.date(2023, 3, 14), "SIVBQ"),
        ("FRC", dt.date(2023, 5, 2), "FRCB"),
        ("PSKY", dt.date(2026, 10, 5), "SKYD"),
        ("EQR", dt.date(2026, 8, 17), "VMRK"),
        # A company reached by a rename is not the departed holder of that ticker.
        ("ACE", dt.date(2015, 1, 2), "CB"),
        ("CB", dt.date(2015, 1, 2), "CB-DELISTED"),
        ("ACT", dt.date(2014, 1, 2), "AGN"),
        ("AGN", dt.date(2014, 1, 2), "AGN-DELISTED"),
        ("ANSS", dt.date(2025, 7, 17), "ANSS-DELISTED"),
        ("NFX", dt.date(2019, 2, 14), "NFX-DELISTED"),
        ("NFX", dt.date(2019, 2, 15), "NFX"),
        ("NYX", dt.date(2013, 11, 12), "NYX-DELISTED"),
        ("NYX", dt.date(2013, 11, 13), "NYX"),
        # The old Ingersoll-Rand is today's Trane; the IR held after is another company.
        ("IR", dt.date(2019, 1, 2), "TT"),
        ("IR", dt.date(2020, 3, 3), "IR"),
    ],
)
def test_a_ticker_resolves_to_the_security_that_held_it(
    ticker: str, as_of: dt.date, identity: str
) -> None:
    assert membership.current_ticker(ticker, as_of) == identity
