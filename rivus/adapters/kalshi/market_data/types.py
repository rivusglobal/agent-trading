"""Typed domain models for Kalshi public sports (NFL, NBA, NHL, CBB & Tennis) market-data."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime
from enum import StrEnum

from rivus.core.market_data.fields.field.types import FieldObservation


class KalshiMarketStatus(StrEnum):
    """Lifecycle status reported by Kalshi REST market endpoints."""

    ACTIVE = "active"
    CLOSED = "closed"
    FINALIZED = "finalized"
    SETTLED = "settled"
    INITIALIZED = "initialized"
    OTHER = "other"

    @classmethod
    def from_raw(cls, raw: str) -> KalshiMarketStatus:
        normalized = raw.strip().lower()
        for member in cls:
            if member.value == normalized:
                return member
        return cls.OTHER


@dataclass(frozen=True)
class KalshiCutoff:
    """Response from ``GET /historical/cutoff``."""

    market_settled_ts: datetime


@dataclass(frozen=True)
class KalshiMarketSummary:
    """Normalized Kalshi binary market metadata from ``/markets`` or ``/historical/markets``."""

    ticker: str
    event_ticker: str
    series_ticker: str
    status: KalshiMarketStatus
    volume: float
    open_time: datetime | None
    close_time: datetime | None
    expected_expiration_time: datetime | None
    settlement_ts: datetime | None
    yes_sub_title: str
    title: str
    is_historical: bool


@dataclass(frozen=True)
class KalshiCandlestick:
    """Normalized 1-minute Kalshi candlestick across live (``*_dollars``/``*_fp``) & historical."""

    end_period_ts: datetime
    yes_bid_close: float | None
    yes_ask_close: float | None
    volume: float | None
    open_interest: float | None


@dataclass(frozen=True)
class ParsedSportsSlug:
    """Validated components of a ``<league>-<away>-<home>-<YYYY-MM-DD>`` Polymarket slug."""

    slug: str
    league_code: str
    away_team: str
    home_team: str
    game_date: date


@dataclass(frozen=True)
class ParsedCbbSlug:
    """Validated components of a ``cbb-<away>-<home>-<YYYY-MM-DD>`` Polymarket slug."""

    slug: str
    away_slug_token: str
    home_slug_token: str
    game_date: date


@dataclass(frozen=True)
class KalshiCbbMatchQuery:
    """Target CBB game identity & ESPN school names for Kalshi ``KXNCAAMBGAME`` matching."""

    slug: str
    home_school: str
    away_school: str
    kickoff_utc: datetime | None = None


@dataclass(frozen=True)
class ParsedTennisSlug:
    """Validated components of an ``(atp|wta)-<p1>-<p2>-<YYYY-MM-DD>`` Polymarket slug."""

    slug: str
    tour_code: str
    first_slug_token: str
    second_slug_token: str
    match_date: date


@dataclass(frozen=True)
class KalshiTennisMatchQuery:
    """Target tennis match identity & Gamma ``ordering == 'home'`` players for Kalshi matching."""

    slug: str
    home_player: str
    away_player: str
    kickoff_utc: datetime | None = None


@dataclass(frozen=True)
class KalshiLeagueMatchSpec:
    """Per-league matching parameters for Polymarket sports slug -> Kalshi binary contracts."""

    league_code: str
    game_series: str
    championship_series: tuple[str, ...]
    team_codes: frozenset[str]
    kalshi_team_aliases: Mapping[str, str]
    espn_team_name_to_code: Mapping[str, str]


@dataclass(frozen=True)
class KalshiMatchQuery:
    """Target game identity & optional orientation/timing hints for Kalshi contract matching."""

    slug: str
    espn_home_name: str | None = None
    kickoff_utc: datetime | None = None


@dataclass(frozen=True)
class KalshiSportsMatch:
    """Matched Kalshi home/away contracts for one ``polymarket_sports:<league>-*`` game."""

    slug: str
    instrument_id: str
    series_ticker: str
    event_ticker: str
    home_ticker: str
    away_ticker: str | None
    home_team: str
    away_team: str
    is_historical: bool
    event_volume: float
    close_time: datetime | None


@dataclass(frozen=True)
class KalshiCandlestickQuery:
    """Typed parameters for one Kalshi candlestick series fetch."""

    series_ticker: str
    ticker: str
    start_ts: int
    end_ts: int
    is_historical: bool
    period_interval: int = 1


@dataclass(frozen=True)
class KalshiSportsSeriesContext:
    """Game & contract metadata for parsing Kalshi candlesticks into FieldStore series."""

    slug: str
    home_ticker: str
    away_ticker: str | None
    kickoff_utc: datetime
    now_utc: datetime


@dataclass(frozen=True)
class KalshiSportsGameSeries:
    """Parsed 1m BAR series and strict-PIT pre-start EVENT snapshots for one game."""

    observations_by_field: Mapping[str, tuple[FieldObservation, ...]]
    bars_parsed: int
    bars_skipped_invalid_quote: int
    pair_sum_median_error: float | None
