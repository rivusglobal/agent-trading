"""Serialization of ``PredictionContractSpec`` rows, with all values as strings for a
deterministic DataFrame schema (also breaks the catalog/discovery import cycle).
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from decimal import Decimal
from typing import Dict, Final, Optional

from rivus.core.prediction_markets.contracts.prediction_contract_spec import (
    PredictionContractSpec,
    direction_window_start,
)
from rivus.core.prediction_markets.contracts.types import LifeEndSource, PredictionContractSubtype


class PredictionContractRowInvalidError(ValueError):
    """A stored spec-catalog row carries a serialized tuple field that is not a JSON list."""


# The stored column of ``PredictionContractSpec.event_url``: written catalogs carry this name.
EVENT_URL_COLUMN: Final = "polymarket_url"


def spec_to_row(s: PredictionContractSpec) -> Dict[str, str]:
    """Serialize a ``PredictionContractSpec`` to a flat dict for Parquet writes.

    All values are strings so the resulting DataFrame has a stable, deterministic
    schema regardless of Decimal / datetime conversion quirks.
    """
    return {
        "instrument_id": s.instrument_id,
        "venue": s.venue,
        "condition_id": s.condition_id,
        "yes_token_id": s.yes_token_id,
        "no_token_id": s.no_token_id,
        "underlying": s.underlying,
        "strike_usd": "" if s.strike_usd is None else str(s.strike_usd),
        "expiry": s.expiry.isoformat(),
        "market_start": s.market_start.isoformat(),
        "contract_subtype": s.contract_subtype,
        "duration_minutes": "" if s.duration_minutes is None else str(s.duration_minutes),
        "question": "" if s.question is None else s.question,
        "slug": "" if s.slug is None else s.slug,
        EVENT_URL_COLUMN: "" if s.event_url is None else s.event_url,
        "outcome_labels": json.dumps(list(s.outcome_labels)),
        "category": "" if s.category is None else s.category,
        "tags": json.dumps(list(s.tags)),
        "liquidity_usd": "" if s.liquidity_usd is None else str(s.liquidity_usd),
        "volume_usd": "" if s.volume_usd is None else str(s.volume_usd),
        "tick_size": "" if s.tick_size is None else str(s.tick_size),
        "neg_risk": "" if s.neg_risk is None else str(s.neg_risk),
        "life_end": "" if s.life_end is None else s.life_end.isoformat(),
        "life_end_source": s.life_end_source.value,
    }


def row_to_spec(row: dict) -> PredictionContractSpec:
    """Deserialize a row dict (as written by ``spec_to_row``) into a spec.

    A row holding Gamma's raw ``startDate`` gets ``market_start = expiry - duration``, as
    ``_parse_spec`` does.
    """
    strike_raw = row["strike_usd"]
    strike: Optional[Decimal]
    if strike_raw is None or strike_raw == "":
        strike = None
    else:
        strike = Decimal(str(strike_raw))
    expiry_raw = row["expiry"]
    expiry = datetime.fromisoformat(str(expiry_raw))
    if expiry.tzinfo is None:
        expiry = expiry.replace(tzinfo=timezone.utc)
    duration_raw = row.get("duration_minutes")
    duration_minutes: Optional[int]
    if duration_raw is None or duration_raw == "":
        duration_minutes = None
    else:
        duration_minutes = int(duration_raw)
    liquidity_usd = _decimal_or_none(row.get("liquidity_usd"))
    volume_usd = _decimal_or_none(row.get("volume_usd"))
    tick_size = _decimal_or_none(row.get("tick_size"))
    neg_risk = _bool_or_none(row.get("neg_risk"))
    market_start_raw = row.get("market_start")
    if market_start_raw is None or market_start_raw == "":
        market_start = datetime(1970, 1, 1, tzinfo=timezone.utc)
    else:
        market_start = datetime.fromisoformat(str(market_start_raw))
        if market_start.tzinfo is None:
            market_start = market_start.replace(tzinfo=timezone.utc)
    contract_subtype = str(row["contract_subtype"])
    # Rows stored before ``life_end`` existed carry neither column: their life ends at
    # the scheduled ``expiry``, stated explicitly as GAMMA_END_DATE.
    life_end_raw = row.get("life_end")
    life_end: Optional[datetime]
    if life_end_raw is None or life_end_raw == "":
        life_end = None
        life_end_source = LifeEndSource.GAMMA_END_DATE
    else:
        life_end = datetime.fromisoformat(str(life_end_raw))
        if life_end.tzinfo is None:
            life_end = life_end.replace(tzinfo=timezone.utc)
        life_end_source = LifeEndSource(str(row["life_end_source"]))
    # Normalize direction-contract market_start at the
    # deserialization boundary too. Catalogs persisted earlier
    # carry Gamma's raw startDate; deriving market_start = expiry - duration
    # here (identical to ``_parse_spec``) makes those rows behave exactly like
    # freshly discovered specs, so backtest-prewarm fetch windows and universe
    # resolution use the coherent question window rather than the raw startDate.
    if (
        contract_subtype == PredictionContractSubtype.DIRECTION
        and duration_minutes is not None
        and duration_minutes > 0
    ):
        market_start = direction_window_start(expiry, duration_minutes)
    return PredictionContractSpec(
        instrument_id=str(row["instrument_id"]),
        venue=str(row["venue"]),
        condition_id=str(row["condition_id"]),
        yes_token_id=str(row["yes_token_id"]),
        no_token_id=str(row["no_token_id"]),
        underlying=str(row["underlying"]),
        strike_usd=strike,
        expiry=expiry,
        contract_subtype=contract_subtype,
        duration_minutes=duration_minutes,
        market_start=market_start,
        question=_optional_str(row.get("question")),
        slug=_optional_str(row.get("slug")),
        event_url=_optional_str(row.get(EVENT_URL_COLUMN)),
        outcome_labels=_json_tuple(row.get("outcome_labels")),
        category=_optional_str(row.get("category")),
        tags=_json_tuple(row.get("tags")),
        liquidity_usd=liquidity_usd,
        volume_usd=volume_usd,
        tick_size=tick_size,
        neg_risk=neg_risk,
        life_end=life_end,
        life_end_source=life_end_source,
    )


def _optional_str(raw: object) -> Optional[str]:
    if raw is None or raw == "":
        return None
    return str(raw)


def _json_tuple(raw: object) -> tuple[str, ...]:
    if raw is None or raw == "":
        return ()
    if isinstance(raw, (list, tuple)):
        return tuple(str(item) for item in raw)
    parsed = json.loads(str(raw))
    if not isinstance(parsed, list):
        raise PredictionContractRowInvalidError("serialized tuple field must be a JSON list")
    return tuple(str(item) for item in parsed)


def _decimal_or_none(raw: object) -> Optional[Decimal]:
    if raw is None or raw == "":
        return None
    return Decimal(str(raw))


def _bool_or_none(raw: object) -> Optional[bool]:
    if raw is None or raw == "":
        return None
    if isinstance(raw, bool):
        return raw
    return str(raw) == "True"
