"""Gamma game events: the Rams outcome is labelled ``LAR`` but the team alias is ``Rams``."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from rivus.adapters.polymarket.game_markets.read_moneyline_tokens import read_moneyline_tokens
from rivus.core.prediction_markets.game_market.errors import GameMarketFetchError

FIXTURES = Path(__file__).parent / "fixtures"
pytestmark = pytest.mark.skipif(
    not any(FIXTURES.glob("gamma_*.json")), reason="data file not distributed in the public copy"
)


def _text(slug: str) -> str:
    return (FIXTURES / f"gamma_{slug}.json").read_text()


@pytest.mark.parametrize(
    ("slug", "home", "home_label", "away_label", "home_index"),
    [
        ("nfl-la-car-2025-11-30", "Carolina Panthers", "Panthers", "LAR", 1),
        ("nfl-la-ari-2025-12-07", "Arizona Cardinals", "Cardinals", "LAR", 1),
        ("nfl-la-car-2025-11-30", "Los Angeles Rams", "LAR", "Panthers", 0),
    ],
)
def test_the_outcome_left_over_belongs_to_the_team_whose_alias_is_not_listed(
    slug: str, home: str, home_label: str, away_label: str, home_index: int
) -> None:
    event = json.loads(_text(slug))
    token_ids = json.loads(event["markets"][0]["clobTokenIds"])

    tokens = read_moneyline_tokens(event, home, slug)

    assert (tokens.home_label, tokens.away_label) == (home_label, away_label)
    assert tokens.yes_token_id == token_ids[home_index]
    assert tokens.no_token_id == token_ids[1 - home_index]


def test_a_market_whose_outcomes_name_neither_team_is_still_refused() -> None:
    event = json.loads(
        _text("nfl-la-car-2025-11-30").replace(
            '[\\"LAR\\", \\"Panthers\\"]', '[\\"Yes\\", \\"No\\"]'
        )
    )
    assert json.loads(event["markets"][0]["outcomes"]) == ["Yes", "No"]
    with pytest.raises(GameMarketFetchError, match="outcomes are not the teams"):
        read_moneyline_tokens(event, "Carolina Panthers", "nfl-la-car-2025-11-30")


def _event_with_outcomes(outcomes: str) -> dict[str, Any]:
    return json.loads(
        _text("nfl-la-car-2025-11-30").replace('[\\"LAR\\", \\"Panthers\\"]', outcomes)
    )


def test_outcomes_that_are_both_aliases_bind_by_alias() -> None:
    event = _event_with_outcomes('[\\"Panthers\\", \\"Rams\\"]')

    tokens = read_moneyline_tokens(event, "Carolina Panthers", "nfl-la-car-2025-11-30")

    token_ids = json.loads(event["markets"][0]["clobTokenIds"])
    assert (tokens.home_label, tokens.away_label) == ("Panthers", "Rams")
    assert (tokens.yes_token_id, tokens.no_token_id) == (token_ids[0], token_ids[1])


def test_a_duplicated_listed_outcome_leaves_nothing_to_infer_and_is_refused() -> None:
    event = _event_with_outcomes('[\\"Panthers\\", \\"Panthers\\"]')

    with pytest.raises(GameMarketFetchError, match="outcomes are not the teams"):
        read_moneyline_tokens(event, "Carolina Panthers", "nfl-la-car-2025-11-30")


def test_the_elimination_is_logged_with_both_labels(caplog: pytest.LogCaptureFixture) -> None:
    event = json.loads(_text("nfl-la-car-2025-11-30"))

    with caplog.at_level("INFO"):
        read_moneyline_tokens(event, "Carolina Panthers", "nfl-la-car-2025-11-30")

    record = next(r for r in caplog.records if r.message == "outcome_label_by_elimination")
    extra = vars(record)
    assert (extra["listed"], extra["other"]) == ("Panthers", "LAR")
