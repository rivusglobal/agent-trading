"""Read a Gamma event's moneyline market and its home/away tokens.

The one home-token rule: the backtest resolver also requires a closed market, the live slate reads
an open one.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping

from rivus.adapters.polymarket.game_markets.cbb_teams import canonical_cbb_team_name
from rivus.adapters.polymarket.game_markets.moneyline_fields import (
    moneyline_string_pair,
    moneyline_text,
)
from rivus.core.infra.storage.json_value import JsonValue
from rivus.core.prediction_markets.game_market.constant import GAMMA_MONEYLINE_MARKET_TYPE
from rivus.core.prediction_markets.game_market.errors import GameMarketFetchError
from rivus.core.prediction_markets.game_market.types import MoneylineTokens

logger = logging.getLogger(__name__)

_CONDITION_ID = re.compile(r"0x[0-9a-f]{64}")
_TOKEN_ID = re.compile(r"[1-9][0-9]{0,99}")


def moneyline_market(event: Mapping[str, JsonValue], slug: str) -> dict[str, JsonValue]:
    """The event's one market of ``sportsMarketType == moneyline``; any other count raises."""
    markets = event.get("markets")
    found = [
        market
        for market in (markets if isinstance(markets, list) else [])
        if isinstance(market, dict)
        and market.get("sportsMarketType") == GAMMA_MONEYLINE_MARKET_TYPE
    ]
    if len(found) != 1:
        raise GameMarketFetchError(
            f"{slug!r}: {len(found)} moneyline markets, not 1", check="moneyline_count"
        )
    return found[0]


def read_moneyline_tokens(
    event: Mapping[str, JsonValue], home_name: str, slug: str
) -> MoneylineTokens:
    """The home team's token as YES and the away team's as NO.

    ``home_name`` is the ESPN home team's displayName. The Gamma team with that ``name`` gives its
    outcome label, so the home token is picked by label and never by outcome position; the other
    Gamma team's label must be the other outcome. The label is the team's ``alias``, except where
    the outcomes carry its ``name`` (NBA events swap the two: name ``Thunder``, alias
    ``Oklahoma City Thunder``).
    """
    outcomes = moneyline_string_pair(moneyline_market(event, slug), "outcomes", slug)
    home_alias, away_alias = _labels(event, home_name, outcomes, slug)
    if home_alias == away_alias:
        # Equal labels cannot tell the two outcomes apart: the YES token would be arbitrary.
        raise GameMarketFetchError(f"{slug!r}: both teams carry the alias", check="alias_equal")
    home_label, away_label = _outcome_labels(outcomes, home_alias, away_alias)
    return tokens_for_labels(event, home_label, away_label, slug)


def _outcome_labels(outcomes: list[str], home_alias: str, away_alias: str) -> tuple[str, str]:
    """``(home, away)`` outcome labels: the aliases, or the one outcome left over by elimination.

    Gamma sometimes labels one outcome with something other than its team's alias (the Rams'
    outcome is ``LAR`` while the team alias is ``Rams``). When exactly one alias is an outcome,
    the other outcome is the other team's: a two-team market has no third outcome. When neither
    alias is an outcome nothing is inferred and ``tokens_for_labels`` refuses the market.
    """
    home_listed, away_listed = home_alias in outcomes, away_alias in outcomes
    if home_listed == away_listed:
        return home_alias, away_alias
    listed = home_alias if home_listed else away_alias
    other = [outcome for outcome in outcomes if outcome != listed]
    if len(other) != 1:
        return home_alias, away_alias
    logger.info("outcome_label_by_elimination", extra={"listed": listed, "other": other[0]})
    return (listed, other[0]) if home_listed else (other[0], listed)


def tokens_for_labels(
    event: Mapping[str, JsonValue], home_label: str, away_label: str, slug: str
) -> MoneylineTokens:
    """The moneyline's tokens with ``home_label``'s outcome as YES; the two outcomes must be
    exactly ``home_label`` and ``away_label``."""
    market = moneyline_market(event, slug)
    outcomes = moneyline_string_pair(market, "outcomes", slug)
    if sorted(outcomes) != sorted([home_label, away_label]):
        raise GameMarketFetchError(
            f"{slug!r}: outcomes are not the teams", check="outcomes_not_teams"
        )
    tokens = moneyline_string_pair(market, "clobTokenIds", slug)
    if tokens[0] == tokens[1] or not all(_TOKEN_ID.fullmatch(token) for token in tokens):
        raise GameMarketFetchError(
            f"{slug!r}: clobTokenIds are not two distinct ids", check="tokens_not_distinct"
        )
    condition_id = moneyline_text(market, "conditionId", slug).lower()
    if not _CONDITION_ID.fullmatch(condition_id):
        raise GameMarketFetchError(
            f"{slug!r}: conditionId is not 0x + 64 hex", check="condition_id_format"
        )
    home = outcomes.index(home_label)
    return MoneylineTokens(
        condition_id=condition_id,
        yes_token_id=tokens[home],
        no_token_id=tokens[1 - home],
        home_label=outcomes[home],
        away_label=outcomes[1 - home],
    )


def _team_outcome_label(team: Mapping[str, JsonValue], outcomes: list[str]) -> str:
    name = str(team["name"])
    raw_alias = team.get("alias")
    alias = raw_alias if isinstance(raw_alias, str) and raw_alias else ""
    if not alias or name in outcomes:
        return name
    return alias


def _labels(
    event: Mapping[str, JsonValue], home_name: str, outcomes: list[str], slug: str
) -> tuple[str, str]:
    """(home label, away label) of an event with exactly two named teams."""
    teams = event.get("teams")
    valid: list[dict[str, JsonValue]] = []
    for team in teams if isinstance(teams, list) else []:
        if not isinstance(team, dict):
            continue
        raw_name = team.get("name")
        raw_alias = team.get("alias")
        if not isinstance(raw_name, str) or not raw_name.strip():
            continue
        if raw_alias is not None and not isinstance(raw_alias, str):
            continue
        valid.append(team)
    home_indices = [idx for idx, team in enumerate(valid) if team["name"] == home_name]
    if not home_indices:
        canon_home = canonical_cbb_team_name(home_name)
        if canon_home:
            home_indices = [
                idx
                for idx, team in enumerate(valid)
                if canonical_cbb_team_name(str(team["name"])) == canon_home
            ]
    if len(valid) != 2 or len(home_indices) != 1:
        raise GameMarketFetchError(
            f"{slug!r}: {len(valid)} named Gamma teams, {len(home_indices)} matching the home "
            f"team; need exactly two and one home",
            check="teams_aliases",
        )
    home_idx = home_indices[0]
    away_idx = 1 - home_idx
    return (
        _team_outcome_label(valid[home_idx], outcomes),
        _team_outcome_label(valid[away_idx], outcomes),
    )
