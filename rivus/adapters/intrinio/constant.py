"""Intrinio ingestion constants."""

from __future__ import annotations

CLIENT_INTRINIO_SENTIMENT = "intrinio_sentiment"

INTRINIO_API_KEY_ENV = "INTRINIO_API_KEY"

INTRINIO_SENTIMENT_SCORE = "intrinio_sentiment_score"

INTRINIO_ARTICLE_COUNT = "intrinio_article_count"

INTRINIO_SENTIMENT_FIELD_NAMES: tuple[str, ...] = (
    INTRINIO_SENTIMENT_SCORE,
    INTRINIO_ARTICLE_COUNT,
)

INTRINIO_SENTIMENT_FETCH_FIELD_ID: dict[str, str] = {
    INTRINIO_SENTIMENT_SCORE: (
        "sum(sentiment_map[sentiment]*sentiment_confidence)/sum(sentiment_confidence), "
        "grouped by calendar month"
    ),
    INTRINIO_ARTICLE_COUNT: "count(articles), grouped by calendar month",
}
