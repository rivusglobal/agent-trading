"""GNewsAdapter — recent news headlines via the gnews library."""

from rivus.core.infra.log.constant import get_logger
from rivus.core.infra.storage.json_value import JsonValue
from rivus.core.market_data.fundamentals.constants import (
    ENRICHER_NEWS_MAX_RESULTS,
    ENRICHER_NEWS_PERIOD,
)
from rivus.core.market_data.fundamentals.vendor_errors import VENDOR_HTTP_ERRORS

logger = get_logger(__name__)


class GNewsAdapter:
    """gnews-backed ``NewsProvider`` implementation."""

    def get_news(self, symbol: str, asset_class: str) -> list[dict[str, JsonValue]]:
        """Fetch recent news headlines via gnews library."""
        try:
            from gnews import GNews

            query = f"{symbol} crypto" if asset_class.startswith("crypto") else f"{symbol} stock"
            gn = GNews(
                period=ENRICHER_NEWS_PERIOD,
                max_results=ENRICHER_NEWS_MAX_RESULTS,
            )
            articles = gn.get_news(query)
            if not articles:
                return []
            return [
                {
                    "title": a.get("title", ""),
                    "published": a.get("published date", ""),
                    "source": (a.get("publisher", {}) or {}).get("title", ""),
                    "url": a.get("url", ""),
                }
                for a in articles[:ENRICHER_NEWS_MAX_RESULTS]
            ]
        except VENDOR_HTTP_ERRORS as exc:
            logger.warning("WebDataEnricher: gnews failed for %s: %s", symbol, exc)
            return []
