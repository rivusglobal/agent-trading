"""Gamma lookup of one rolling 5m direction market by its predictable slug."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Protocol

import requests
from pydantic import BaseModel, Field, TypeAdapter

from rivus.core.prediction_markets.clob_capture.records import WINDOW_SECONDS, WindowKey
from rivus.core.prediction_markets.contracts.prediction_contract_spec import PredictionContractSpec
from rivus.core.prediction_markets.discovery.constant import GAMMA_API_URL

_REQUEST_TIMEOUT_SECONDS = 15


@dataclass(frozen=True)
class WindowTokens:
    """The two outcome tokens of one window's market."""

    window: WindowKey
    condition_id: str
    up_token_id: str
    down_token_id: str


class WindowResolver(Protocol):
    def resolve(self, window: WindowKey) -> WindowTokens | None:
        """The window's tokens, or ``None`` while Gamma has not listed the market yet."""
        ...


class _GammaMarket(BaseModel):
    """The Gamma ``/markets`` fields of a direction market; outcomes and tokens are JSON strings."""

    condition_id: str = Field(alias="conditionId")
    outcomes: str
    clob_token_ids: str = Field(alias="clobTokenIds")


_MARKETS = TypeAdapter(list[_GammaMarket])


class GammaResponse(Protocol):
    def raise_for_status(self) -> None: ...
    def json(self) -> object: ...


class GammaSession(Protocol):
    """The slice of ``requests.Session`` the resolver uses."""

    def get(self, url: str, *, params: dict[str, str], timeout: float) -> GammaResponse: ...


class GammaWindowResolver:
    """Resolves ``<asset>-updown-5m-<window_start>`` through Gamma ``/markets?slug=``."""

    def __init__(self, session: GammaSession) -> None:
        self._session = session

    @classmethod
    def with_new_session(cls) -> GammaWindowResolver:
        return cls(requests.Session())

    def resolve(self, window: WindowKey) -> WindowTokens | None:
        slug = f"{window.asset}-updown-5m-{window.window_start}"
        response = self._session.get(
            f"{GAMMA_API_URL}/markets", params={"slug": slug}, timeout=_REQUEST_TIMEOUT_SECONDS
        )
        response.raise_for_status()
        markets = _MARKETS.validate_python(response.json())
        if not markets:
            return None
        if len(markets) != 1:
            raise ValueError(f"Gamma returned {len(markets)} markets for slug {slug}")
        market = markets[0]
        by_label = dict(
            zip(json.loads(market.outcomes), json.loads(market.clob_token_ids), strict=True)
        )
        if set(by_label) != {"Up", "Down"}:
            raise ValueError(f"{slug}: outcomes {sorted(by_label)} are not Up/Down")
        return WindowTokens(window, market.condition_id, by_label["Up"], by_label["Down"])


def outcome_spec(tokens: WindowTokens, token_id: str) -> PredictionContractSpec:
    """A spec that makes ``token_id`` the stream client's one subscribed (YES) token.

    The client subscribes only a spec's YES token and drops its sibling, but a trade prints on
    exactly one of the two tokens, so each outcome token is registered as its own spec. The
    placeholder NO token is never subscribed.
    """
    start = datetime.fromtimestamp(tokens.window.window_start, tz=timezone.utc)
    return PredictionContractSpec(
        instrument_id=f"polymarket:{token_id}",
        venue="polymarket",
        condition_id=tokens.condition_id,
        yes_token_id=token_id,
        no_token_id=f"unsubscribed:{token_id}",
        underlying=tokens.window.asset.upper(),
        strike_usd=None,
        expiry=datetime.fromtimestamp(tokens.window.window_start + WINDOW_SECONDS, tz=timezone.utc),
        contract_subtype="direction",
        duration_minutes=WINDOW_SECONDS // 60,
        market_start=start,
    )
