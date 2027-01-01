"""Shared Polymarket CLOB/Gamma helpers for NBA live feeds."""

from __future__ import annotations

import atexit
import logging
import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Mapping

import requests

from rivus.adapters.espn.nba_game_event_resolver import resolve_game_event
from rivus.adapters.local.http import (
    PooledGetRequest,
    create_stateless_http_session,
    pooled_http_get,
)
from rivus.adapters.polymarket.game_markets.nba_errors import NbaMarketUnmappableError
from rivus.adapters.polymarket.game_markets.nba_teams import match_tricode
from rivus.core.infra.process.state import register_process_cache
from rivus.core.market_data.http_pool import BoundedClientLeasePool
from rivus.core.prediction_markets.data.constant import NBA_TRADE_FETCH_MAX_WORKERS

logger = logging.getLogger(__name__)

_CLOB_API = "https://clob.polymarket.com"
_GAMMA_API = "https://gamma-api.polymarket.com"
_USER_AGENT = "Mozilla/5.0"
# Retained for tests that monkeypatch ``nba_helpers._SESSION`` or ``_SESSION.get``.
_SESSION = requests.Session()
_SESSION.headers["User-Agent"] = _USER_AGENT
_DEFAULT_SESSION = _SESSION
_DEFAULT_SESSION_GET = _SESSION.get


def _make_session() -> requests.Session:
    return create_stateless_http_session(user_agent=_USER_AGENT)


_HTTP_SESSION_POOL: BoundedClientLeasePool[requests.Session] = BoundedClientLeasePool(
    factory=_make_session,
    close=lambda session: session.close(),
    max_size=NBA_TRADE_FETCH_MAX_WORKERS,
    name="polymarket_nba_helpers",
)
atexit.register(_HTTP_SESSION_POOL.close)
register_process_cache(
    "rivus.adapters.polymarket.game_markets.nba_helpers._HTTP_SESSION_POOL",
    _HTTP_SESSION_POOL.drain,
)


def _session_get(url: str, params: dict | None = None, timeout: int = 30) -> requests.Response:
    if _SESSION is not _DEFAULT_SESSION or _SESSION.get != _DEFAULT_SESSION_GET:
        return _SESSION.get(url, params=params, timeout=timeout)
    return pooled_http_get(
        _HTTP_SESSION_POOL, PooledGetRequest(url=url, params=params, timeout=timeout)
    )


CONDITION_ID_PATTERN = r"0x[0-9a-fA-F]{64}"
# A binary-market price tick is at most 1; a larger value is a malformed payload.
MAX_TICK_SIZE = Decimal("1")


def _clob_get(path: str, params: dict | None = None) -> dict:
    """GET from the Polymarket CLOB API."""
    resp = _session_get(f"{_CLOB_API}{path}", params=params, timeout=30)
    resp.raise_for_status()
    return resp.json()


def _gamma_get(path: str, params: dict | None = None) -> dict:
    """GET from the Polymarket Gamma API."""
    resp = _session_get(f"{_GAMMA_API}{path}", params=params, timeout=30)
    resp.raise_for_status()
    return resp.json()


@dataclass(frozen=True)
class NbaTokenResolution:
    """One game's resolved venue identity, as discovery found it.

    ``condition_id`` and ``gamma_market_row`` are retained because live-execution
    registration must capture THIS game's venue fee schedule. The row is the one
    this resolver already fetched, so capturing the schedule costs no second venue read.
    """

    home_token_id: str
    away_token_id: str
    tick_size: str
    neg_risk: bool
    condition_id: str
    gamma_market_row: Mapping[str, object]


def _condition_id(chosen_market: Mapping[str, object], slug: str) -> object:
    """The market's raw condition id, refused unless it is 0x + 64 hex digits."""
    condition_id = chosen_market.get("conditionId") or chosen_market.get("condition_id")
    if not condition_id:
        raise NbaMarketUnmappableError(f"Polymarket market for {slug!r} has no condition_id")
    # The id is interpolated into a CLOB URL path: refuse anything but 0x + 64 hex digits.
    if re.fullmatch(CONDITION_ID_PATTERN, str(condition_id), re.ASCII) is None:
        raise NbaMarketUnmappableError(
            f"Polymarket market for {slug!r} has a malformed condition_id"
        )
    return condition_id


def _clob_tokens_and_outcomes(clob_market: dict, slug: str) -> tuple[list[dict], list[str]]:
    """The CLOB market's token dicts and their outcome strings, fail-loud on any bad shape."""
    tokens = clob_market.get("tokens") if isinstance(clob_market, dict) else None
    if not isinstance(tokens, list) or not all(isinstance(t, dict) for t in tokens):
        raise NbaMarketUnmappableError(
            f"CLOB market for slug={slug!r} has malformed tokens: {tokens!r}"
        )

    raw_outcomes = [(t.get("outcome") or "") for t in tokens]
    if not all(isinstance(o, str) for o in raw_outcomes):
        raise NbaMarketUnmappableError(
            f"CLOB market for slug={slug!r} has non-string outcomes: {raw_outcomes!r}"
        )
    return tokens, raw_outcomes


def _home_and_away_tokens(
    tokens: list[dict],
    raw_outcomes: list[str],
    home_tricode: str,
    away_tricode: str,
    slug: str,
) -> tuple[tuple[dict, str], tuple[dict, str]]:
    """Map the two tokens to ``((home_token, home_outcome), (away_token, away_outcome))``."""
    home_up = home_tricode.upper()
    away_up = away_tricode.upper()

    # Exactly two outcomes for a moneyline market — fail loud otherwise.
    if len(tokens) != 2:
        raise NbaMarketUnmappableError(
            f"Expected exactly 2 tokens for slug={slug!r} "
            f"(home={home_up}, away={away_up}); got {len(tokens)}: outcomes={raw_outcomes!r}"
        )

    # Map each token's outcome (team nickname, e.g. "Knicks") → NBA tricode via
    # the single-source catalog mapping. Fail loud on any unmappable outcome —
    # NO positional fallback (that was the silent wrong-team bug).
    tricode_for_token = []
    for token, outcome in zip(tokens, raw_outcomes, strict=False):
        found = match_tricode(outcome)
        tc = found.team_id
        if tc is None:
            raise NbaMarketUnmappableError(
                f"Cannot map Polymarket outcome to an NBA tricode: {found.describe()} for "
                f"slug={slug!r} (home={home_up}, away={away_up}); outcomes={raw_outcomes!r}"
            )
        tricode_for_token.append((token, outcome, tc))

    home_match = next((t for t in tricode_for_token if t[2] == home_up), None)
    if home_match is None:
        raise NbaMarketUnmappableError(
            f"No token outcome maps to home tricode {home_up} for slug={slug!r} "
            f"(away={away_up}); outcomes={raw_outcomes!r}"
        )

    home_token, home_outcome, _ = home_match
    # With exactly 2 tokens and the home token identified, the other token is
    # provably present — but resolve it explicitly rather than suppress the type error.
    away_match = next((t for t in tricode_for_token if t[0] is not home_token), None)
    if away_match is None:
        raise NbaMarketUnmappableError(
            f"Could not isolate the away token for slug={slug!r} "
            f"(home={home_up}, away={away_up}); outcomes={raw_outcomes!r}"
        )
    away_token, away_outcome, away_tc = away_match

    # Verify the away token actually maps to the expected away tricode — without
    # this the away side could be silently mislabeled (e.g. a third team).
    if away_tc != away_up:
        raise NbaMarketUnmappableError(
            f"Away token outcome {away_outcome!r} maps to {away_tc}, expected "
            f"{away_up} for slug={slug!r}; outcomes={raw_outcomes!r}"
        )
    return (home_token, home_outcome), (away_token, away_outcome)


def _token_ids(
    home: tuple[dict, str], away: tuple[dict, str], raw_outcomes: list[str], slug: str
) -> tuple[str, str]:
    """The home and away token ids, each required to be a non-empty string."""
    (home_token, home_outcome), (away_token, away_outcome) = home, away
    home_token_id = home_token.get("token_id") or home_token.get("tokenId") or ""
    if not home_token_id:
        raise NbaMarketUnmappableError(
            f"Home token for slug={slug!r} (outcome={home_outcome!r}) has no "
            f"token_id/tokenId; outcomes={raw_outcomes!r}"
        )
    away_token_id = away_token.get("token_id") or away_token.get("tokenId") or ""
    if not away_token_id:
        raise NbaMarketUnmappableError(
            f"Away token for slug={slug!r} (outcome={away_outcome!r}) has no "
            f"token_id/tokenId; outcomes={raw_outcomes!r}"
        )
    if not isinstance(home_token_id, str) or not isinstance(away_token_id, str):
        raise NbaMarketUnmappableError(f"CLOB market for slug={slug!r} has a non-string token id")
    return home_token_id, away_token_id


def _tick_size(clob_market: dict, slug: str) -> str:
    """The market's tick size as a string, refused unless a finite value in (0, MAX]."""
    tick_size: str = str(clob_market.get("minimum_tick_size", "0.01"))
    try:
        tick = Decimal(tick_size)
    except InvalidOperation as exc:
        raise NbaMarketUnmappableError(
            f"CLOB market for slug={slug!r} has non-numeric tick size"
        ) from exc
    if not tick.is_finite() or tick <= 0 or tick > MAX_TICK_SIZE:
        raise NbaMarketUnmappableError(
            f"CLOB market for slug={slug!r} has invalid tick size {tick_size!r}"
        )
    return tick_size


def resolve_home_token(
    home_tricode: str,
    away_tricode: str,
    game_date: str,
) -> NbaTokenResolution:
    """Resolve the Polymarket YES tokens for an NBA moneyline market.

    Return an ``NbaTokenResolution`` (home/away token ids, tick size, neg-risk,
    the market's condition id, and the raw Gamma market row it came from —
    retained for the live fee-schedule capture).
    Raises NbaMarketUnmappableError if the market cannot be found or either token cannot
    be unambiguously mapped to its expected tricode.

    Token selection is explicit, order-independent, and fail-loud on BOTH
    sides: each of the two outcomes is mapped to an NBA tricode via the
    single-source catalog mapping, the home token must map to ``home_tricode``
    and the away token must map to ``away_tricode``. There is NO positional
    fallback (``tokens[1]``) — a token that maps to a third team, an
    unmappable/blank outcome, or a wrong-team away outcome all raise rather
    than silently mislabel a side.
    """
    game_event = resolve_game_event(away_tricode, home_tricode, game_date, _gamma_get)
    slug = game_event.slug
    chosen_market = game_event.moneyline_market
    logger.info(
        "polymarket_nba_token_lookup",
        extra={"slug": slug, "home": home_tricode, "away": away_tricode},
    )

    condition_id = _condition_id(chosen_market, slug)

    clob_market = _clob_get(f"/markets/{condition_id}")
    tokens, raw_outcomes = _clob_tokens_and_outcomes(clob_market, slug)
    home, away = _home_and_away_tokens(tokens, raw_outcomes, home_tricode, away_tricode, slug)
    home_token_id, away_token_id = _token_ids(home, away, raw_outcomes, slug)
    tick_size = _tick_size(clob_market, slug)
    neg_risk: bool = bool(clob_market.get("neg_risk", False))

    logger.info(
        "polymarket_nba_token_resolved",
        extra={
            "slug": slug,
            "home": home_tricode,
            "away": away_tricode,
            "home_token_id": home_token_id,
            "away_token_id": away_token_id,
            "home_outcome": home[1],
            "away_outcome": away[1],
            "condition_id": str(condition_id).lower(),
        },
    )

    return NbaTokenResolution(
        home_token_id=home_token_id,
        away_token_id=away_token_id,
        tick_size=tick_size,
        neg_risk=neg_risk,
        condition_id=str(condition_id).lower(),
        gamma_market_row=chosen_market,
    )
