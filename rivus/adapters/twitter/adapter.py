"""TwitterAdapter — Twitter/X sentiment via tweepy + VADER."""

import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from rivus.adapters.local.text_tone import nltk_sentiment_analyzer
from rivus.core.infra.log.constant import get_logger
from rivus.core.infra.storage.json_value import JsonValue
from rivus.core.market_data.fundamentals.constants import ENRICHER_SOCIAL_MAX_POSTS
from rivus.core.market_data.fundamentals.vendor_errors import (
    TWITTER_EXCEPTION_NAMES,
    vendor_errors,
)

logger = get_logger(__name__)


class TwitterAdapter:
    """tweepy-backed ``TwitterProvider`` (Twitter/X sentiment half only)."""

    def get_twitter(self, symbol: str, as_of_date: Optional[str] = None) -> dict[str, JsonValue]:
        """Fetch Twitter/X sentiment for a symbol via tweepy (optional bearer token).

        The free API only searches the last 7 days from now, so any ``as_of_date`` returns
        ``{}`` rather than leaking present-day tweets into a past context.
        """
        bearer_token = os.environ.get("TWITTER_BEARER_TOKEN")
        if not bearer_token:
            return {}
        if as_of_date is not None:
            logger.debug(
                "WebDataEnricher: twitter cannot honor as_of_date=%s for %s "
                "(free API is last-7d-from-now only) — returning empty",
                as_of_date,
                symbol,
            )
            return {}
        try:
            import tweepy

            client = tweepy.Client(bearer_token=bearer_token)
            sia = nltk_sentiment_analyzer()

            query = f"${symbol} -is:retweet"
            response = client.search_recent_tweets(
                query=query,
                # Fetch extra tweets beyond max_posts to allow filtering low-engagement noise
                max_results=min(100, ENRICHER_SOCIAL_MAX_POSTS + 20),
                tweet_fields=["public_metrics", "created_at"],
            )

            if not response.data:
                return {}

            tweets_data: List[Dict[str, Any]] = []
            sentiments: List[float] = []

            for tweet in response.data:
                score = sia.polarity_scores(tweet.text)["compound"]
                sentiments.append(score)
                metrics = tweet.public_metrics or {}
                tweet_ts = (
                    tweet.created_at.timestamp()
                    if tweet.created_at
                    else datetime.now(tz=timezone.utc).timestamp()
                )
                tweets_data.append(
                    {
                        "text": tweet.text,
                        "likes": metrics.get("like_count", 0),
                        "retweets": metrics.get("retweet_count", 0),
                        "sentiment": score,
                        "created_utc": tweet_ts,
                    }
                )

            # Sort by likes descending, cap at max posts
            tweets_data.sort(key=lambda t: t["likes"], reverse=True)
            top_tweets = tweets_data[:ENRICHER_SOCIAL_MAX_POSTS]

            return {
                "tweet_count": len(tweets_data),
                "avg_sentiment": round(sum(sentiments) / len(sentiments), 4),
                "top_tweets": [
                    {
                        "text": t["text"],
                        "likes": t["likes"],
                        "retweets": t["retweets"],
                        "sentiment": t["sentiment"],
                        "created_utc": t["created_utc"],
                    }
                    for t in top_tweets
                ],
            }
        except vendor_errors(*TWITTER_EXCEPTION_NAMES) as exc:
            logger.warning("WebDataEnricher: twitter sentiment failed for %s: %s", symbol, exc)
            return {}
