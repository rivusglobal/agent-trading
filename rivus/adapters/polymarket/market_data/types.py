"""Small value types and enums of ``rivus.adapters.polymarket.market_data``."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

from rivus.core.prediction_markets.data.errors import DataApiInvalidPayloadError


def _first_event_mapping(row: Mapping[str, object]) -> Mapping[str, object] | None:
    events = row.get("events")
    if isinstance(events, list) and events and isinstance(events[0], Mapping):
        return events[0]
    return None


def _extract_gamma_tags(containers: Tuple[Mapping[str, object] | None, ...]) -> Tuple[str, ...]:
    tags: list[str] = []
    seen: set[str] = set()
    for container in containers:
        raw_tags = None if container is None else container.get("tags")
        if not isinstance(raw_tags, list):
            continue
        for item in raw_tags:
            candidates = (
                (item.get("label"), item.get("slug")) if isinstance(item, Mapping) else (item,)
            )
            for val in candidates:
                if isinstance(val, str) and (clean := val.strip()) and clean.lower() not in seen:
                    seen.add(clean.lower())
                    tags.append(clean)
    return tuple(tags)


def _extract_gamma_category(containers: Tuple[Mapping[str, object] | None, ...]) -> Optional[str]:
    for container in containers:
        raw_cat = None if container is None else container.get("category")
        if isinstance(raw_cat, str) and raw_cat.strip():
            return raw_cat.strip()
    return None


@dataclass(frozen=True)
class GammaMarketTagRow:
    """Typed boundary projection of one Gamma ``/markets?include_tag=true`` row."""

    condition_id: str
    event_id: Optional[str]
    raw_tags: Tuple[str, ...]
    category: Optional[str]

    @classmethod
    def from_gamma_row(cls, row: Mapping[str, object]) -> Optional["GammaMarketTagRow"]:
        """Extract immutable condition_id, parent event_id, tags, and category from a Gamma row."""
        raw_cid = row.get("conditionId")
        if not isinstance(raw_cid, str) or not raw_cid.strip():
            return None
        first_event = _first_event_mapping(row)
        raw_id = None if first_event is None else first_event.get("id")
        event_id = str(raw_id).strip() if raw_id is not None and str(raw_id).strip() else None
        containers = (row, first_event)
        return cls(
            condition_id=raw_cid.strip().lower(),
            event_id=event_id,
            raw_tags=_extract_gamma_tags(containers),
            category=_extract_gamma_category(containers),
        )


@dataclass(frozen=True)
class PolymarketDataApiPage:
    """``rows`` of one page and the cursor of the next (``None`` on the last page)."""

    rows: Tuple[Dict[str, Any], ...]
    next_cursor: Optional[str]

    @classmethod
    def from_payload(cls, payload: object, *, what: str, where: str) -> "PolymarketDataApiPage":
        """Validate the envelope or raise ``DataApiInvalidPayloadError``.

        Never defaults a missing field (a missing key is a ``KeyError``)."""
        label = f"Polymarket Data API {what} for {where}"
        if not isinstance(payload, dict):
            raise DataApiInvalidPayloadError(
                f"{label}: response must be an object, got {type(payload).__name__}"
            )
        data = payload["data"]
        pagination = payload["pagination"]
        if not isinstance(data, list) or any(not isinstance(row, dict) for row in data):
            raise ValueError(f"{label}: 'data' must be a list of objects")
        has_more = pagination["has_more"]
        next_cursor = pagination["next_cursor"]
        if not isinstance(has_more, bool):
            raise DataApiInvalidPayloadError(f"{label}: pagination.has_more must be a boolean")
        if has_more and not (isinstance(next_cursor, str) and next_cursor):
            raise ValueError(f"{label}: has_more is true but next_cursor is empty")
        return cls(rows=tuple(data), next_cursor=next_cursor if has_more else None)
