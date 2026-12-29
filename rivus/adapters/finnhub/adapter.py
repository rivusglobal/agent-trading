"""FinnhubAdapter — company news via Finnhub REST JSON API (``FINNHUB_API_KEY``)."""

from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone
from typing import Optional

import requests

from rivus.adapters.local.http import (
    send_without_url_secrets,
    vendor_key,
)
from rivus.core.infra.log.constant import get_logger
from rivus.core.infra.storage.json_value import JsonValue
from rivus.core.market_data.bars.ensure.vendor_text import redact_vendor_text
from rivus.core.market_data.fundamentals.constants import (
    ENRICHER_FINNHUB_COMPANY_NEWS_URL,
    ENRICHER_NEWS_MAX_RESULTS,
    ENRICHER_NEWS_WINDOW_DAYS,
    ENRICHER_TIMEOUT_SECONDS,
)
from rivus.core.market_data.fundamentals.vendor_errors import VENDOR_HTTP_ERRORS

logger = get_logger(__name__)


class FinnhubAdapter:
    """Finnhub-backed ``NewsProvider`` implementation (requires ``FINNHUB_API_KEY``)."""

    def __init__(self, timeout: int = ENRICHER_TIMEOUT_SECONDS) -> None:
        self._timeout = timeout

    def get_news(
        self,
        symbol: str,
        asset_class: str = "stock",
        as_of_date: Optional[str] = None,
    ) -> list[dict[str, JsonValue]]:
        """Fetch company news from Finnhub (optional, requires FINNHUB_API_KEY)."""
        del asset_class
        api_key = (os.environ.get("FINNHUB_API_KEY") or "").strip()
        if not api_key:
            return []

        if as_of_date is not None:
            end_dt = datetime.strptime(as_of_date, "%Y-%m-%d")
        else:
            end_dt = datetime.now()
        start_dt = end_dt - timedelta(days=ENRICHER_NEWS_WINDOW_DAYS)
        to_str = end_dt.strftime("%Y-%m-%d")
        from_str = start_dt.strftime("%Y-%m-%d")

        # Inclusive end of the as-of day (UTC) — articles after this leak.
        as_of_cutoff_epoch: Optional[float] = None
        if as_of_date is not None:
            as_of_cutoff_epoch = end_dt.replace(
                hour=23, minute=59, second=59, tzinfo=timezone.utc
            ).timestamp()

        registered_key = vendor_key(api_key)
        try:
            response = send_without_url_secrets(
                lambda: requests.get(
                    ENRICHER_FINNHUB_COMPANY_NEWS_URL,
                    params={"symbol": symbol, "from": from_str, "to": to_str},
                    headers={"X-Finnhub-Token": registered_key},
                    timeout=self._timeout,
                )
            )
            response.raise_for_status()
            payload = response.json()
            if not isinstance(payload, list):
                logger.warning(
                    "WebDataEnricher: finnhub returned unexpected payload for %s: %s",
                    symbol,
                    type(payload).__name__,
                )
                return []
            news = [item for item in payload if isinstance(item, dict)]
            if as_of_cutoff_epoch is not None:
                news = [n for n in news if not _is_after(n.get("datetime"), as_of_cutoff_epoch)]
            return [
                {
                    "headline": n.get("headline", ""),
                    "source": n.get("source", ""),
                    "datetime": n.get("datetime", ""),
                    "summary": n.get("summary", ""),
                    "sentiment": n.get("sentiment"),
                    "url": n.get("url", ""),
                }
                for n in news[:ENRICHER_NEWS_MAX_RESULTS]
            ]
        except VENDOR_HTTP_ERRORS as exc:
            logger.warning(
                "WebDataEnricher: finnhub failed for %s: %s", symbol, redact_vendor_text(str(exc))
            )
            return []


def _is_after(article_epoch: object, cutoff_epoch: float) -> bool:
    """True if a Finnhub article epoch is strictly after the as-of cutoff.

    Non-numeric / missing timestamps are treated as not-after (kept) so a
    malformed feed row is never silently dropped by the date filter.
    """
    if isinstance(article_epoch, bool) or not isinstance(article_epoch, (int, float)):
        return False
    return float(article_epoch) > cutoff_epoch
