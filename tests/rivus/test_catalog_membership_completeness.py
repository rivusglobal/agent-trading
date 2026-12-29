"""Every ticker of the checked-in index membership files has a catalog seed row or an approved,
reasoned exception."""

from __future__ import annotations

import datetime as dt

import pytest
from hypothesis import given
from hypothesis import strategies as st

from rivus.core.market_data.catalog import seed_data
from rivus.core.market_data.catalog.coverage import unheld_games
from rivus.core.market_data.catalog.seed_data import (
    load_a_share_seed,
    load_coverage_exceptions,
    load_csi_membership_seed,
    load_sp500_ever_member_symbols,
    load_us_equity_seed,
)


def _excepted(universe: str) -> set[str]:
    return {e.symbol for e in load_coverage_exceptions() if e.index_id == universe}


def _index_members() -> dict[str, set[str]]:
    members: dict[str, set[str]] = {"sp500": set(load_sp500_ever_member_symbols())}
    for snapshot in load_csi_membership_seed():
        members.setdefault(f"csi{snapshot.index_code}", set()).update(snapshot.members)
    return members


def _seeded(universe: str) -> set[str]:
    if universe == "sp500":
        return {entry.symbol for entry in load_us_equity_seed()}
    return {entry.fetch_symbol for entry in load_a_share_seed()}


_NEEDS_WITHHELD_SEEDS = pytest.mark.skipif(
    not (
        seed_data._CSI_MEMBERSHIP_CSV.is_file()
        and seed_data._A_SHARE_SEED_CSV.is_file()
        and seed_data._PRIVATE_SP500_MEMBERS_CSV.is_file()
        and seed_data._PRIVATE_US_EQUITY_SEED_CSV.is_file()
    ),
    reason="data file not distributed in the public copy",
)


@_NEEDS_WITHHELD_SEEDS
def test_every_index_member_has_a_seed_row_or_an_exception() -> None:
    members_by_universe = _index_members()
    assert members_by_universe["sp500"]
    missing = {
        universe: sorted(members - _seeded(universe) - _excepted(universe))
        for universe, members in members_by_universe.items()
    }
    assert missing == {universe: [] for universe in missing}


@_NEEDS_WITHHELD_SEEDS
def test_no_index_exception_outlives_its_gap() -> None:
    for universe in _index_members():
        assert _excepted(universe) & _seeded(universe) == set()


_GAMES = st.dictionaries(
    st.dates(dt.date(2026, 1, 1), dt.date(2026, 1, 10)), st.integers(1, 5), max_size=6
)


@given(_GAMES, _GAMES)
def test_a_stored_game_covers_at_most_one_finished_game(
    finished: dict[dt.date, int], held: dict[dt.date, int]
) -> None:
    missing = len(unheld_games(finished, held))
    assert max(0, sum(finished.values()) - sum(held.values())) <= missing
    assert missing <= sum(finished.values())
    assert unheld_games(finished, finished) == ()
