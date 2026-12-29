"""FearGreedAdapter — Crypto Fear & Greed Index (alternative.me)."""

import requests

from rivus.core.infra.log.constant import get_logger
from rivus.core.infra.storage.json_value import JsonValue
from rivus.core.market_data.fundamentals.constants import (
    ENRICHER_FEAR_GREED_LIMIT,
    ENRICHER_FEAR_GREED_URL,
    ENRICHER_TIMEOUT_SECONDS,
)
from rivus.core.market_data.fundamentals.vendor_errors import VENDOR_HTTP_ERRORS

logger = get_logger(__name__)


class FearGreedAdapter:
    """Alternative.me-backed ``FearGreedProvider`` (fear & greed half only)."""

    def __init__(self, timeout: int = ENRICHER_TIMEOUT_SECONDS) -> None:
        self._timeout = timeout

    def get_fear_greed(self) -> dict[str, JsonValue]:
        """Fetch Crypto Fear & Greed Index from alternative.me (zero auth)."""
        try:
            resp = requests.get(
                ENRICHER_FEAR_GREED_URL,
                params={"limit": ENRICHER_FEAR_GREED_LIMIT},
                timeout=self._timeout,
            )
            resp.raise_for_status()
            data = resp.json().get("data", [])
            if not data:
                return {}
            latest = data[0]
            return {
                "value": int(latest.get("value", 0)),
                "classification": latest.get("value_classification", ""),
                "timestamp": latest.get("timestamp", ""),
                "history": [
                    {"value": int(d.get("value", 0)), "date": d.get("timestamp", "")}
                    for d in data[:ENRICHER_FEAR_GREED_LIMIT]
                ],
            }
        except VENDOR_HTTP_ERRORS as exc:
            logger.warning("WebDataEnricher: fear & greed failed: %s", exc)
            return {}
