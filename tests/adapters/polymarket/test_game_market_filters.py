"""Focused tests for GameMarketFilter fields, fail-closed matching, and live discovery."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest

from rivus.adapters.local.storage.local_backend import LocalStorageBackend
from rivus.adapters.polymarket.discovery import stored_universe_bars as stored_bars_mod
from rivus.adapters.polymarket.discovery.nba_universe_filter import season_games_index
from rivus.adapters.polymarket.discovery.universe_bar_extent import (
    schedule_game_metadata,
    stored_bar_extent,
)
from rivus.adapters.polymarket.game_markets.game_market_feed_seams import GameMarketFeedSeams
from rivus.adapters.polymarket.game_markets.resolve_game_market_filter import (
    resolve_game_market_filter,
)
from rivus.adapters.polymarket.market_data.game_market_price_client import (
    LiveGameFilter,
    PolymarketGameMarketPriceClient,
)
from rivus.core.infra.storage.json_value import JsonValue
from rivus.core.market_data.bars.timestamp_convention import stamped_parquet_bytes
from rivus.core.prediction_markets.data.types import NbaWindowGame
from rivus.core.prediction_markets.discovery.nba_universe_filter_spec import NbaUniverseFilter
from rivus.core.prediction_markets.discovery.types import BarExtent
from rivus.core.prediction_markets.game_market.filter import GameMarketFilter
from rivus.core.prediction_markets.game_market.game_slug_league import slug_date
from rivus.core.prediction_markets.game_market.league_table import (
    league_spec,
    venue_only_league_spec,
)
from rivus.core.prediction_markets.stored_coverage_gate import Outcomes, StoredCoverageEnsure

_UTC = timezone.utc


@dataclass(frozen=True)
class _ScoreboardEventSpec:
    event_id: str
    home: str
    away: str
    kickoff: datetime
    season_type: JsonValue = 2
    include_season: bool = True
    competition_type: str = "STD"


def _noop_ensure_step() -> StoredCoverageEnsure:
    def _strict_slug_day(slug: str) -> date:
        day = slug_date(slug)
        assert day is not None
        return day

    return StoredCoverageEnsure(
        ensure_nba_games=lambda *_args: Outcomes(()),
        nba_bar_key_prefix="bar/polymarket_nba_",
        sports_fetchers=lambda _backend: {},
        slug_day=_strict_slug_day,
    )


def _nba_gamma_event(
    slug: str,
    home: str,
    away: str,
    kickoff: datetime,
    digit: str,
) -> dict[str, JsonValue]:
    return {
        "id": slug,
        "slug": slug,
        "endDate": (kickoff + timedelta(days=7)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "closed": False,
        "teams": [
            {"name": away, "ordering": "away"},
            {"name": home, "ordering": "home"},
        ],
        "markets": [
            {
                "slug": slug,
                "sportsMarketType": "moneyline",
                "question": slug,
                "outcomes": json.dumps([away, home]),
                "clobTokenIds": json.dumps([digit * 20, digit * 21]),
                "conditionId": "0x" + digit * 64,
                "gameStartTime": kickoff.strftime("%Y-%m-%d %H:%M:%S+00"),
                "closed": False,
                "negRisk": False,
                "orderPriceMinTickSize": 0.01,
            }
        ],
    }


def _nba_scoreboard_event(spec: _ScoreboardEventSpec) -> JsonValue:
    event: dict[str, JsonValue] = {
        "id": spec.event_id,
        "date": spec.kickoff.strftime("%Y-%m-%dT%H:%MZ"),
        "status": {"type": {"state": "pre"}},
        "competitions": [
            {
                "type": {"abbreviation": spec.competition_type},
                "competitors": [
                    {
                        "homeAway": "home",
                        "team": {"shortDisplayName": spec.home, "displayName": spec.home},
                    },
                    {
                        "homeAway": "away",
                        "team": {"shortDisplayName": spec.away, "displayName": spec.away},
                    },
                ],
            }
        ],
    }
    if spec.include_season:
        event["season"] = {"type": spec.season_type}
    return event


def test_game_market_filter_open_ended_dates_and_bounds() -> None:
    nba = league_spec("nba")

    unbounded = GameMarketFilter.from_dict({"league": "nba"})
    assert unbounded.first_day is None
    assert unbounded.last_day is None
    assert unbounded.game_types is None
    assert unbounded.calendar_years is None
    assert unbounded.min_games_played is None

    start_only = GameMarketFilter.from_dict({"league": "nba", "start_date": "2026-01-15"})
    assert start_only.first_day == date(2026, 1, 15)
    assert start_only.last_day is None

    end_only = GameMarketFilter.from_dict({"league": "nba", "end_date": "2026-04-20"})
    assert end_only.first_day is None
    assert end_only.last_day == date(2026, 4, 20)

    bounded = GameMarketFilter.from_dict(
        {"league": "nba", "start_date": "2026-01-15", "end_date": "2026-04-20"}
    )
    assert bounded.first_day == date(2026, 1, 15)
    assert bounded.last_day == date(2026, 4, 20)

    with pytest.raises(ValueError, match="after end_date"):
        GameMarketFilter.from_dict(
            {"league": "nba", "start_date": "2026-04-21", "end_date": "2026-04-20"}
        )
    with pytest.raises(ValueError, match="after end_date"):
        GameMarketFilter(nba, date(2026, 4, 21), date(2026, 4, 20))
    with pytest.raises(ValueError, match="spans"):
        GameMarketFilter(nba, date(2025, 1, 1), date(2026, 6, 1))
    with pytest.raises(ValueError, match="must lie in"):
        GameMarketFilter(nba, date(1999, 12, 31), None)

    for omitted in ("teams", "team_match", "wins_team", "min_wins", "max_wins"):
        assert not hasattr(unbounded, omitted)


def test_game_market_filter_field_validation_and_normalization() -> None:
    parsed = GameMarketFilter.from_dict(
        {
            "league": "nba",
            "game_types": [" Regular ", "PLAYOFF", "regular"],
            "calendar_years": [2025, 2026, 2025],
            "min_games_played": 0,
        }
    )
    assert parsed.game_types == ("regular", "playoff")
    assert parsed.calendar_years == (2025, 2026)
    assert parsed.min_games_played == 0

    direct = GameMarketFilter(
        league_spec("nba"),
        game_types=(" PlayIn ", "playoff"),
        calendar_years=(2026,),
        min_games_played=10,
    )
    assert direct.game_types == ("playin", "playoff")
    assert direct.calendar_years == (2026,)
    assert direct.min_games_played == 10

    for bad_types in ([], (), "playoff", ["unknown"], [123]):
        with pytest.raises((TypeError, ValueError)):
            GameMarketFilter.from_dict({"league": "nba", "game_types": bad_types})

    for bad_years in ([], (), "2026", [True], [False], [2026.0], ["2026"], [999], [1999], [2101]):
        with pytest.raises((TypeError, ValueError)):
            GameMarketFilter.from_dict({"league": "nba", "calendar_years": bad_years})

    for bad_min in (-1, True, False, 5.0, "5"):
        with pytest.raises((TypeError, ValueError)):
            GameMarketFilter.from_dict({"league": "nba", "min_games_played": bad_min})


def test_game_market_filter_matches_fail_closed() -> None:
    nba = league_spec("nba")

    open_filt = GameMarketFilter(nba)
    assert open_filt.matches_day(None) is True
    assert open_filt.matches_game(day=None) is True

    strict_filt = GameMarketFilter(
        nba,
        first_day=date(2026, 1, 1),
        last_day=date(2026, 12, 31),
        game_types=("regular", "playoff"),
        calendar_years=(2026,),
        min_games_played=5,
    )
    assert strict_filt.matches_day(None) is False
    assert strict_filt.matches_day(date(2025, 12, 31)) is False
    assert strict_filt.matches_day(date(2026, 3, 10)) is True

    assert (
        strict_filt.matches_game(
            day=date(2026, 3, 10),
            game_type="PLAYOFF",
            home_games_played=5,
            away_games_played=12,
        )
        is True
    )
    assert (
        strict_filt.matches_game(
            day=date(2026, 3, 10),
            game_type="preseason",
            home_games_played=10,
            away_games_played=10,
        )
        is False
    )
    assert (
        strict_filt.matches_game(
            day=date(2026, 3, 10),
            game_type=None,
            home_games_played=10,
            away_games_played=10,
        )
        is False
    )
    assert (
        strict_filt.matches_game(
            day=date(2026, 3, 10),
            game_type="regular",
            home_games_played=4,
            away_games_played=10,
        )
        is False
    )
    assert (
        strict_filt.matches_game(
            day=date(2026, 3, 10),
            game_type="regular",
            home_games_played=None,
            away_games_played=10,
        )
        is False
    )
    assert (
        strict_filt.matches_game(
            day=date(2026, 3, 10),
            game_type="regular",
            home_games_played=True,
            away_games_played=10,
        )
        is False
    )


def test_resolve_game_market_filter_enforces_dates_game_types_and_min_games_played(
    tmp_path: Path,
) -> None:
    nba = league_spec("nba")
    kickoff = datetime(2026, 4, 20, 23, 0, tzinfo=_UTC)
    backend = LocalStorageBackend(root_dir=tmp_path)
    for slug in (
        "nba-bos-nyk-2026-04-20",
        "nba-lal-gsw-2026-04-20",
        "nba-mia-phi-2026-04-20",
    ):
        bar_frame = pd.DataFrame(
            {
                "timestamp": [kickoff],
                "open": [0.5],
                "high": [0.5],
                "low": [0.5],
                "close": [0.5],
                "volume": [1.0],
            }
        )
        gs_frame = pd.DataFrame(
            {
                "timestamp": [kickoff],
                "home_score": [0],
                "away_score": [0],
                "period": [1],
                "period_seconds_remaining": [720],
                "ended": [False],
            }
        )
        backend.write_bytes(
            f"bar/polymarket_sports_{slug}_15s_20260420_20260420.parquet",
            stamped_parquet_bytes(bar_frame),
        )
        backend.write_bytes(
            f"bar/polymarket_sports_{slug}_15s_20260420_20260420_sg_gamestate.parquet",
            stamped_parquet_bytes(gs_frame),
        )
    gamma_events: list[JsonValue] = [
        _nba_gamma_event("nba-bos-nyk-2026-04-20", "Knicks", "Celtics", kickoff, "1"),
        _nba_gamma_event("nba-lal-gsw-2026-04-20", "Warriors", "Lakers", kickoff, "2"),
        _nba_gamma_event("nba-mia-phi-2026-04-20", "76ers", "Heat", kickoff, "3"),
    ]
    scoreboard_events: list[JsonValue] = [
        _nba_scoreboard_event(
            _ScoreboardEventSpec("e1", "Knicks", "Celtics", kickoff, season_type=3)
        ),
        _nba_scoreboard_event(
            _ScoreboardEventSpec("e2", "Warriors", "Lakers", kickoff, season_type=1)
        ),
        _nba_scoreboard_event(
            _ScoreboardEventSpec("e3", "76ers", "Heat", kickoff, include_season=False)
        ),
    ]

    def get_json(url: str, params: Mapping[str, str]) -> dict[str, JsonValue] | list[JsonValue]:
        if url.endswith("/sports"):
            return [{"sport": "nba", "series": "10345", "primaryTagId": 745}]
        if url.endswith("/events"):
            return gamma_events
        if url.endswith("/scoreboard"):
            if params.get("dates") == "20260420":
                return {"events": scoreboard_events}
            return {"events": []}
        raise AssertionError(f"unexpected request {url} {params}")

    with pytest.raises(ValueError, match="explicit start_date and end_date"):
        resolve_game_market_filter(GameMarketFilter(nba), get_json, _noop_ensure_step())
    with pytest.raises(ValueError, match="min_games_played"):
        resolve_game_market_filter(
            GameMarketFilter(nba, date(2026, 4, 20), date(2026, 4, 20), min_games_played=1),
            get_json,
            _noop_ensure_step(),
        )

    playoff_only = GameMarketFilter(
        nba,
        date(2026, 4, 20),
        date(2026, 4, 20),
        game_types=("playoff",),
        calendar_years=(2026,),
    )
    resolved = resolve_game_market_filter(
        playoff_only, get_json, _noop_ensure_step(), bar_backend=backend
    )
    assert resolved.instrument_ids == ("polymarket_sports:nba-bos-nyk-2026-04-20",)
    assert resolved.excluded == ()

    wrong_year = GameMarketFilter(
        nba,
        date(2026, 4, 20),
        date(2026, 4, 20),
        calendar_years=(2025,),
    )
    empty_res = resolve_game_market_filter(wrong_year, get_json, _noop_ensure_step())
    assert empty_res.instrument_ids == ()
    assert empty_res.excluded == ()

    def atp_get_json(url: str, params: Mapping[str, str]) -> dict[str, JsonValue] | list[JsonValue]:
        del params
        if url.endswith("/events"):
            return []
        return [{"sport": "atp", "series": "10365"}]

    atp = venue_only_league_spec("atp")
    atp_res = resolve_game_market_filter(
        GameMarketFilter(atp, date(2026, 4, 20), date(2026, 4, 20), game_types=("regular",)),
        atp_get_json,
        _noop_ensure_step(),
    )
    assert atp_res.instrument_ids == ()


def test_price_client_filters_game_types_and_calendar_years() -> None:
    now = datetime(2026, 4, 20, 21, 0, tzinfo=_UTC)
    kickoff = datetime(2026, 4, 20, 23, 0, tzinfo=_UTC)
    specs = [
        ("nba-reg-bos-2026-04-20", "e_reg", "Celtics", "Bulls", 2, True, "STD", "1"),
        ("nba-pre-nyk-2026-04-20", "e_pre", "Knicks", "Nets", 1, True, "STD", "2"),
        ("nba-pin-mia-2026-04-20", "e_pin", "Heat", "Hawks", 5, True, "STD", "3"),
        ("nba-ply-lal-2026-04-20", "e_ply", "Lakers", "Suns", 3, True, "STD", "4"),
        ("nba-ast-gsw-2026-04-20", "e_ast", "Warriors", "Kings", 2, True, "ALLSTAR", "5"),
        ("nba-cup-mil-2026-04-20", "e_cup", "Bucks", "Pacers", 2, True, "CC", "6"),
        ("nba-unk-den-2026-04-20", "e_unk", "Nuggets", "Jazz", 2, False, "STD", "7"),
    ]
    gamma_by_slug: dict[str, JsonValue] = {
        slug: _nba_gamma_event(slug, home, away, kickoff, digit)
        for slug, _eid, home, away, _st, _inc, _ct, digit in specs
    }
    scoreboard_events: list[JsonValue] = [
        _nba_scoreboard_event(
            _ScoreboardEventSpec(
                eid,
                home,
                away,
                kickoff,
                season_type=st,
                include_season=inc,
                competition_type=ct,
            )
        )
        for _slug, eid, home, away, st, inc, ct, _digit in specs
    ]

    def get_json(url: str, params: Mapping[str, str]) -> dict[str, JsonValue] | list[JsonValue]:
        if url.endswith("/sports"):
            return [{"sport": "nba", "series": "10345", "primaryTagId": 745}]
        if url.endswith("/events"):
            slug = params.get("slug")
            if slug is not None:
                return [gamma_by_slug[slug]] if slug in gamma_by_slug else []
            return list(gamma_by_slug.values())
        if url.endswith("/scoreboard"):
            if params.get("dates") == "20260420":
                return {"events": scoreboard_events}
            return {"events": []}
        raise AssertionError(f"unexpected request {url} {params}")

    def _run_refresh(live_filter: LiveGameFilter | None) -> list[str]:
        feed = PolymarketGameMarketPriceClient(
            leagues=(league_spec("nba"),),
            poll_interval_s=0.0,
            seams=GameMarketFeedSeams(
                get_json=get_json,
                fetch_tape=lambda *_a, **_k: [],
                now=lambda: now,
                sleep=lambda _s: None,
            ),
            live_filter=live_filter,
        )
        feed.connect([])
        feed._refresh_slate()
        return [game.slug for game in feed.tracked_games()]

    assert _run_refresh(None) == sorted(gamma_by_slug)
    assert _run_refresh(LiveGameFilter(game_types=("regular", "playin", "playoff"))) == [
        "nba-pin-mia-2026-04-20",
        "nba-ply-lal-2026-04-20",
        "nba-reg-bos-2026-04-20",
    ]
    assert _run_refresh(LiveGameFilter(game_types=("playoff",))) == ["nba-ply-lal-2026-04-20"]
    assert _run_refresh(LiveGameFilter(game_types=("playoff",), calendar_years=(2025,))) == []
    assert _run_refresh(LiveGameFilter(game_types=("playoff",), calendar_years=(2026,))) == [
        "nba-ply-lal-2026-04-20"
    ]

    with pytest.raises(ValueError):
        LiveGameFilter(game_types=())
    with pytest.raises(ValueError):
        LiveGameFilter(game_types=("bogus",))
    with pytest.raises(TypeError):
        LiveGameFilter(calendar_years=(True,))


def test_price_client_non_nba_uses_season_type_only_and_fails_closed_on_venue_only() -> None:
    now = datetime(2026, 3, 19, 17, 0, tzinfo=_UTC)
    kickoff = datetime(2026, 3, 19, 18, 0, tzinfo=_UTC)
    cbb_slug = "cbb-duke-unc-2026-03-19"
    atp_slug = "atp-alpha-beta-2026-03-19"
    cbb_event: JsonValue = _nba_gamma_event(
        cbb_slug, "North Carolina Tar Heels", "Duke Blue Devils", kickoff, "1"
    )
    atp_event: JsonValue = _nba_gamma_event(atp_slug, "Alpha Ace", "Beta Ace", kickoff, "2")

    def get_json(url: str, params: Mapping[str, str]) -> dict[str, JsonValue] | list[JsonValue]:
        if url.endswith("/sports"):
            return [{"sport": "cbb", "series": "10470"}, {"sport": "atp", "series": "10365"}]
        if url.endswith("/events"):
            slug = params.get("slug")
            if slug == cbb_slug:
                return [cbb_event]
            if slug == atp_slug:
                return [atp_event]
            if params.get("series_id") == "10365":
                return [atp_event]
            return [cbb_event]
        if url.endswith("/scoreboard"):
            if params.get("dates") == "20260319":
                return {
                    "events": [
                        _nba_scoreboard_event(
                            _ScoreboardEventSpec(
                                "c1",
                                "North Carolina Tar Heels",
                                "Duke Blue Devils",
                                kickoff,
                                season_type=2,
                                competition_type="CC",
                            )
                        )
                    ]
                }
            return {"events": []}
        raise AssertionError(f"unexpected request {url} {params}")

    feed = PolymarketGameMarketPriceClient(
        leagues=(league_spec("cbb"),),
        polymarket_only_leagues=(venue_only_league_spec("atp"),),
        poll_interval_s=0.0,
        seams=GameMarketFeedSeams(
            get_json=get_json,
            fetch_tape=lambda *_a, **_k: [],
            now=lambda: now,
            sleep=lambda _s: None,
        ),
        live_filter=LiveGameFilter(game_types=("regular",)),
    )
    feed.connect([])
    feed._refresh_slate()
    # CBB with competition_type="CC" and season_type=2 stays REGULAR; ATP lacks game_type metadata.
    assert [game.slug for game in feed.tracked_games()] == [cbb_slug]


def _nba_schedule_row(
    game_id: str,
    day: str,
    away: str,
    home: str,
    game_type: str = "regular",
) -> NbaWindowGame:
    return {
        "game_id": game_id,
        "date": day,
        "home_team": home,
        "away_team": away,
        "home_score": 100,
        "away_score": 95,
        "tipoff_utc": f"{day}T23:00:00Z",
        "status": "final",
        "game_type": game_type,
    }


def _sample_nba_schedule() -> list[NbaWindowGame]:
    # BOS, NYK, LAL, GSW each play 5 strictly prior days before 2026-01-10.
    # MIA and PHI only play 2 prior days before 2026-01-10.
    rows: list[NbaWindowGame] = []
    for idx in range(1, 6):
        day = f"2026-01-0{idx}"
        rows.append(_nba_schedule_row(f"nba-bos-nyk-{day}", day, "BOS", "NYK", "regular"))
        rows.append(_nba_schedule_row(f"nba-lal-gsw-{day}", day, "LAL", "GSW", "regular"))
    for idx in (1, 2):
        day = f"2026-01-0{idx}"
        rows.append(_nba_schedule_row(f"nba-mia-phi-{day}", day, "MIA", "PHI", "regular"))
    # Target day games: matching regular (>=5), excluded preseason (>=5), excluded regular (<5).
    rows.append(_nba_schedule_row("nba-bos-nyk-2026-01-10", "2026-01-10", "BOS", "NYK", "regular"))
    rows.append(
        _nba_schedule_row("nba-lal-gsw-2026-01-10", "2026-01-10", "LAL", "GSW", "preseason")
    )
    rows.append(_nba_schedule_row("nba-mia-phi-2026-01-10", "2026-01-10", "MIA", "PHI", "regular"))
    return rows


def test_stored_bar_extent_joins_schedule_metadata_and_refuses_missing_metadata(
    tmp_path: Path,
) -> None:
    backend = LocalStorageBackend(root_dir=tmp_path)
    backend.write_bytes(
        "bar/polymarket_sports_nba-bos-nyk-2025-11-03_15s_20251103_20251104.parquet",
        b"x",
    )
    backend.write_bytes(
        "bar/polymarket_sports_nba-bos-nyk-2026-01-10_15s_20260110_20260111.parquet",
        b"x",
    )
    backend.write_bytes(
        "bar/polymarket_sports_nba-lal-gsw-2026-01-10_15s_20260112_20260113.parquet",
        b"x",
    )
    backend.write_bytes(
        "bar/polymarket_sports_nba-mia-phi-2026-01-10_15s_20260114_20260115.parquet",
        b"x",
    )
    backend.write_bytes(
        "bar/polymarket_sports_nba-den-phx-2026-01-10_15s_20260116_20260117.parquet",
        b"x",
    )

    open_extent = stored_bar_extent(
        [{"asset_class": "game_market", "league": "nba"}],
        worldview_frequency="15s",
        backend=backend,
    )
    assert open_extent == BarExtent(date(2025, 11, 3), date(2026, 1, 17))

    year_extent = stored_bar_extent(
        [{"asset_class": "game_market", "league": "nba", "calendar_years": [2026]}],
        worldview_frequency="15s",
        backend=backend,
    )
    assert year_extent == BarExtent(date(2026, 1, 10), date(2026, 1, 17))

    schedule = _sample_nba_schedule()
    filtered_extent = stored_bar_extent(
        [
            {
                "asset_class": "game_market",
                "league": "nba",
                "game_types": ["regular"],
                "min_games_played": 5,
            }
        ],
        worldview_frequency="15s",
        backend=backend,
        schedule_games=schedule,
    )
    # Only nba-bos-nyk-2026-01-10 matches regular + >=5 prior games (preseason, <5, and unscheduled
    # slugs are all excluded).
    assert filtered_extent == BarExtent(date(2026, 1, 10), date(2026, 1, 11))

    with pytest.raises(ValueError, match="game_types"):
        stored_bar_extent(
            [{"asset_class": "game_market", "league": "nba", "game_types": ["playoff"]}],
            worldview_frequency="15s",
            backend=backend,
        )
    with pytest.raises(ValueError, match="min_games_played"):
        stored_bar_extent(
            [{"asset_class": "game_market", "league": "nba", "min_games_played": 5}],
            worldview_frequency="15s",
            backend=backend,
        )
    with pytest.raises(ValueError, match="game_types, min_games_played"):
        stored_bar_extent(
            [
                {
                    "asset_class": "game_market",
                    "league": "nfl",
                    "game_types": ["regular"],
                    "min_games_played": 2,
                }
            ],
            worldview_frequency="1m",
            backend=backend,
            schedule_games=schedule,
        )


def test_nba_stored_bars_joins_schedule_metadata_and_skips_lookup_when_unneeded(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = LocalStorageBackend(root_dir=tmp_path)
    for slug, start_d, end_d in (
        ("nba-bos-nyk-2026-01-10", "20260110", "20260111"),
        ("nba-lal-gsw-2026-01-10", "20260110", "20260111"),
        ("nba-mia-phi-2026-01-10", "20260110", "20260111"),
        ("nba-den-phx-2026-01-10", "20260110", "20260111"),
    ):
        backend.write_bytes(
            f"bar/polymarket_sports_{slug}_15s_{start_d}_{end_d}.parquet",
            b"x",
        )

    calls: list[tuple[str, str, bool]] = []
    schedule = _sample_nba_schedule()

    def fake_games_for_window(
        start_date: str, end_date: str, *, refresh: bool
    ) -> list[NbaWindowGame]:
        calls.append((start_date, end_date, refresh))
        return schedule

    monkeypatch.setattr(stored_bars_mod, "get_storage_backend", lambda: backend)
    monkeypatch.setattr(stored_bars_mod, "games_for_window", fake_games_for_window)

    unfiltered = stored_bars_mod.nba_stored_bars(
        [{"asset_class": "game_market", "league": "nba"}],
        "15s",
        "2026-01-10",
        "2026-01-11",
    )
    assert unfiltered is not None
    assert len(unfiltered.scheduled) == 4
    assert calls == []

    filtered = stored_bars_mod.nba_stored_bars(
        [
            {
                "asset_class": "game_market",
                "league": "nba",
                "game_types": ["regular"],
                "min_games_played": 5,
            }
        ],
        "15s",
        "2026-01-01",
        "2026-01-11",
    )
    assert filtered is not None
    assert [game.game_id for game in filtered.scheduled] == ["nba-bos-nyk-2026-01-10"]
    assert calls == [("2026-01-01", "2026-01-11", False)]

    with pytest.raises(ValueError, match="game_types"):
        stored_bars_mod.nba_stored_bars(
            [{"asset_class": "game_market", "league": "nfl", "game_types": ["regular"]}],
            "1m",
            "2026-01-01",
            "2026-01-11",
        )
    with pytest.raises(ValueError, match="min_games_played"):
        stored_bars_mod.nba_stored_bars(
            [{"asset_class": "game_market", "league": "cbb", "min_games_played": 3}],
            "1m",
            "2026-01-01",
            "2026-01-11",
        )


def test_empty_schedule_metadata_raises_instead_of_empty_bars_or_bar_gap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = LocalStorageBackend(root_dir=tmp_path)
    backend.write_bytes(
        "bar/polymarket_sports_nba-bos-nyk-2026-01-10_15s_20260110_20260111.parquet",
        b"x",
    )
    monkeypatch.setattr(stored_bars_mod, "get_storage_backend", lambda: backend)
    monkeypatch.setattr(stored_bars_mod, "games_for_window", lambda *_a, **_k: [])

    cases: tuple[tuple[str, dict[str, JsonValue]], ...] = (
        ("game_types", {"asset_class": "game_market", "league": "nba", "game_types": ["regular"]}),
        (
            "min_games_played",
            {"asset_class": "game_market", "league": "nba", "min_games_played": 2},
        ),
    )
    for constraint, filt in cases:
        with pytest.raises(ValueError, match=constraint):
            stored_bars_mod.nba_stored_bars([filt], "15s", "2026-01-01", "2026-01-11")
        with pytest.raises(ValueError, match=constraint):
            stored_bar_extent(
                [filt],
                worldview_frequency="15s",
                backend=backend,
                schedule_games=[],
            )


def test_schedule_game_metadata_resets_counts_across_nba_seasons() -> None:
    rows = [
        _nba_schedule_row(f"nba-bos-nyk-2025-03-0{idx}", f"2025-03-0{idx}", "BOS", "NYK")
        for idx in range(1, 4)
    ]
    rows.append(_nba_schedule_row("nba-bos-nyk-2025-10-20", "2025-10-20", "BOS", "NYK"))
    target = _nba_schedule_row("nba-bos-nyk-2025-10-22", "2025-10-22", "BOS", "NYK")
    rows.append(target)

    meta = schedule_game_metadata(rows)
    assert meta["nba-bos-nyk-2025-10-22"].home_games_played == 1
    assert meta["nba-bos-nyk-2025-10-22"].away_games_played == 1

    filt = GameMarketFilter(league_spec("nba"), min_games_played=2)
    assert (
        filt.matches_game(
            day=date(2025, 10, 22),
            game_type=meta["nba-bos-nyk-2025-10-22"].game_type,
            home_games_played=meta["nba-bos-nyk-2025-10-22"].home_games_played,
            away_games_played=meta["nba-bos-nyk-2025-10-22"].away_games_played,
        )
        is False
    )
    legacy = NbaUniverseFilter(asset_class="nba", game_types=("regular",), min_games_played=2)
    assert legacy.matches_game(target, season_games_index(rows)["2025-26"]) is False
