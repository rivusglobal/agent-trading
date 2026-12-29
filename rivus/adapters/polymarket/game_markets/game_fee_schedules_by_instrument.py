"""Each game instrument's fee schedule, read from its own Gamma moneyline market row."""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from datetime import datetime, timezone
from typing import Final

from rivus.adapters.polymarket.discovery.fee_schedule_parser import parse_gamma_fee_schedule
from rivus.adapters.polymarket.discovery.spec_discovery import GAMMA_API_HOST
from rivus.adapters.polymarket.game_markets.bounded_json_get import bounded_json_get
from rivus.adapters.polymarket.game_markets.fetch_gamma_event import fetch_gamma_event
from rivus.adapters.polymarket.game_markets.read_moneyline_tokens import moneyline_market
from rivus.adapters.polymarket.resolution_stage import warm_durable_fee_schedules
from rivus.core.infra.storage.json_value import JsonValue
from rivus.core.market_data.errors.code import stored_class_name
from rivus.core.market_data.paths import get_storage_backend
from rivus.core.prediction_markets.discovery.venue_fee_schedule_store import VenueFeeScheduleStore
from rivus.core.prediction_markets.game_market.errors import GameMarketFetchError
from rivus.core.prediction_markets.game_market.json_get import JsonGet
from rivus.core.prediction_markets.game_market.types import FetchFailureKind
from rivus.core.prediction_markets.instrument_convention import instrument_slug
from rivus.core.trading.engine.venue.fee_schedule import VenueFeeSchedule

logger = logging.getLogger(__name__)

_ATTEMPTS: Final = 3
# Gamma answered and has no such single market; any other fetch error is an outage and raises.
_NO_ROW_CHECKS: Final = frozenset({"event_not_one", "moneyline_count"})


def _event(slug: str, get_json: JsonGet) -> dict[str, JsonValue]:
    for attempt in range(1, _ATTEMPTS):
        try:
            return fetch_gamma_event(slug, get_json)
        except GameMarketFetchError as exc:
            if exc.kind is not FetchFailureKind.UNAVAILABLE:
                raise
            time.sleep(attempt)
    return fetch_gamma_event(slug, get_json)


def game_fee_schedules_by_instrument(
    instrument_ids: Sequence[str], get_json: JsonGet = bounded_json_get
) -> dict[str, VenueFeeSchedule]:
    """``{instrument_id: schedule}``; an id whose market has no readable fee row is absent.

    A condition already in the fee store keeps its stored row, as a backtest does; a new one
    is appended. No rate is ever assumed.
    """
    captured_at = datetime.now(timezone.utc)
    found: dict[str, VenueFeeSchedule] = {}
    for instrument_id in instrument_ids:
        slug = instrument_slug(instrument_id)
        try:
            row = moneyline_market(_event(slug, get_json), slug)
            found[instrument_id] = parse_gamma_fee_schedule(row, captured_at, GAMMA_API_HOST)
        except GameMarketFetchError as exc:
            if exc.check not in _NO_ROW_CHECKS:
                raise
            logger.warning(
                "game_fee_row_missing",
                extra={"instrument_id": instrument_id, "reason": exc.check},
            )
        except (KeyError, ValueError) as exc:
            logger.warning(
                "game_fee_row_missing",
                extra={"instrument_id": instrument_id, "reason": stored_class_name(exc)},
            )
    backend = get_storage_backend()
    stored = VenueFeeScheduleStore(backend).load_latest()
    warm_durable_fee_schedules(backend, [s for s in found.values() if s.condition_id not in stored])
    return {i: stored.get(s.condition_id, s) for i, s in found.items()}
