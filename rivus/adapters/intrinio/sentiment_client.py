"""Intrinio article-level news-sentiment ``PeriodFetchSource`` client.

Paid: requires ``INTRINIO_API_KEY`` and raises
:class:`CredentialsNotConfiguredError` without it. This is NEWS sentiment, not
social/crowd sentiment: never name it "social sentiment".
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from urllib.parse import quote

import pyarrow as pa
import requests

from rivus.adapters.intrinio.constant import CLIENT_INTRINIO_SENTIMENT, INTRINIO_API_KEY_ENV
from rivus.adapters.local.http import vendor_key
from rivus.core.market_data.bars.ensure.vendor_text import redact_vendor_text
from rivus.core.market_data.bars.sources.period_fetch_source import (
    CachePeriod,
    PeriodFetchSource,
    PeriodGrain,
)
from rivus.core.market_data.fields.ingestion.errors import CredentialsNotConfiguredError

_NEWS_URL_TEMPLATE = "https://api-v2.intrinio.com/companies/{symbol}/news"
_HTTP_TIMEOUT_SECONDS = 20
# A vendor bug returning a constant/non-advancing `next_page` token would
# otherwise loop forever, holding this fetch's Postgres claim past its TTL
# (fetch_coalescer's 600s lock) -- cap and fail loudly instead.
_MAX_PAGES = 500

_EMPTY_TABLE_SCHEMA = pa.schema(
    [
        ("symbol", pa.string()),
        ("article_id", pa.string()),
        ("title", pa.string()),
        ("publication_date", pa.string()),
        ("availability_date", pa.string()),
        ("sentiment", pa.string()),
        ("sentiment_confidence", pa.float64()),
        ("url", pa.string()),
    ]
)


def _month_bounds(period: CachePeriod) -> tuple[date, date]:
    start = date(period.year, period.index, 1)
    end = date(period.year + (1 if period.index == 12 else 0), (period.index % 12) + 1, 1)
    return start, end


@dataclass(frozen=True)
class IntrinioSentimentClient(PeriodFetchSource):
    """`PeriodFetchSource` for Intrinio article-level news sentiment."""

    api_key: str = field(default_factory=lambda: _resolve_api_key(), repr=False)
    session: requests.Session = field(default_factory=requests.Session)
    source_id: str = CLIENT_INTRINIO_SENTIMENT
    period_grain: PeriodGrain = PeriodGrain.MONTH
    artifact_suffix: str = ".parquet"

    def __post_init__(self) -> None:
        object.__setattr__(self, "api_key", vendor_key(self.api_key))

    def fetch_period(self, symbol: str, period: CachePeriod) -> pa.Table:
        start, end = _month_bounds(period)
        rows: list[dict[str, object]] = []
        next_page: str | None = None
        news_url = _NEWS_URL_TEMPLATE.format(symbol=quote(symbol, safe=""))
        for _page_number in range(_MAX_PAGES):
            params: dict[str, str] = {
                "before": end.isoformat(),
                "after": start.isoformat(),
            }
            if next_page is not None:
                params["next_page"] = next_page
            response = self.session.get(
                news_url,
                params=params,
                headers={"Authorization": f"Bearer {self.api_key}"},
                timeout=_HTTP_TIMEOUT_SECONDS,
            )
            if not (200 <= response.status_code < 300):
                raise ConnectionError(
                    f"Intrinio news-sentiment request for {symbol!r} {period.key!r} "
                    f"failed with HTTP {response.status_code}: "
                    f"{redact_vendor_text(response.text)[:240]}"
                )
            payload = response.json()
            for article in payload.get("news", []):
                publication_date = article.get("publication_date")
                if not publication_date:
                    continue
                article_date = datetime.fromisoformat(
                    publication_date.replace("Z", "+00:00")
                ).date()
                if not (start <= article_date < end):
                    continue
                if "sentiment_confidence" not in article or article["sentiment_confidence"] is None:
                    raise ValueError(
                        f"Intrinio news-sentiment article {article.get('id')!r} for "
                        f"{symbol!r} is missing required field 'sentiment_confidence'"
                    )
                if "sentiment" not in article or article["sentiment"] is None:
                    raise ValueError(
                        f"Intrinio news-sentiment article {article.get('id')!r} for "
                        f"{symbol!r} is missing required field 'sentiment'"
                    )
                rows.append(
                    {
                        "symbol": symbol,
                        "article_id": str(article.get("id", "")),
                        "title": article.get("title", ""),
                        "publication_date": publication_date,
                        "availability_date": publication_date,
                        "sentiment": article["sentiment"],
                        "sentiment_confidence": float(article["sentiment_confidence"]),
                        "url": article.get("url", ""),
                    }
                )
            next_page = payload.get("next_page")
            if not next_page:
                break
        else:
            raise RuntimeError(
                f"Intrinio news-sentiment pagination for {symbol!r} {period.key!r} "
                f"did not terminate within {_MAX_PAGES} pages -- a vendor bug "
                "returning a non-advancing next_page token, or a genuinely "
                "unbounded result set"
            )

        return pa.Table.from_pylist(rows, schema=_EMPTY_TABLE_SCHEMA)

    def is_period_satisfied(self, symbol: str, period: CachePeriod, table: pa.Table) -> bool:
        # No news published for a symbol in a given month is a genuine,
        # confirmed-empty result for that month -- not a partial fetch.
        return True


def _resolve_api_key() -> str:
    import os

    resolved = os.environ.get(INTRINIO_API_KEY_ENV)
    if not resolved:
        raise CredentialsNotConfiguredError(
            vendor=CLIENT_INTRINIO_SENTIMENT, env_var=INTRINIO_API_KEY_ENV
        )
    return resolved
