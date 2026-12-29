"""RedditAdapter — Reddit sentiment via PRAW + VADER."""

import os
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any, Dict, List, Optional

from rivus.adapters.local.text_tone import nltk_sentiment_analyzer
from rivus.core.infra.log.constant import get_logger
from rivus.core.infra.storage.json_value import JsonValue
from rivus.core.market_data.fundamentals.constants import (
    ENRICHER_REDDIT_SUBREDDITS,
    ENRICHER_SOCIAL_LOOKBACK_DAYS,
    ENRICHER_SOCIAL_MAX_POSTS,
    SOCIAL_REDDIT_USER_AGENT,
)
from rivus.core.market_data.fundamentals.vendor_errors import REDDIT_EXCEPTION_NAMES, vendor_errors

logger = get_logger(__name__)

if TYPE_CHECKING:
    import praw


def _reddit_client(client_id: str, client_secret: str) -> "praw.Reddit":
    """The one place a PRAW client is constructed (read-only, app-only auth)."""
    import praw

    return praw.Reddit(
        client_id=client_id,
        client_secret=client_secret,
        user_agent=SOCIAL_REDDIT_USER_AGENT,
    )


class RedditAdapter:
    """PRAW-backed ``RedditProvider`` (Reddit sentiment half only)."""

    def get_reddit(self, symbol: str, as_of_date: Optional[str] = None) -> dict[str, JsonValue]:
        """Fetch Reddit sentiment for a symbol via PRAW (optional, requires credentials).

        With ``as_of_date``, posts after the end of that day are excluded so nothing later leaks.
        """
        client_id = os.environ.get("REDDIT_CLIENT_ID")
        client_secret = os.environ.get("REDDIT_CLIENT_SECRET")
        if not client_id or not client_secret:
            return {}

        if as_of_date is not None:
            end_dt = datetime.strptime(as_of_date, "%Y-%m-%d").replace(tzinfo=timezone.utc)
            upper_epoch: Optional[float] = end_dt.replace(hour=23, minute=59, second=59).timestamp()
        else:
            end_dt = datetime.now(tz=timezone.utc)
            upper_epoch = None
        cutoff = (end_dt - timedelta(days=ENRICHER_SOCIAL_LOOKBACK_DAYS)).timestamp()

        try:
            reddit = _reddit_client(client_id, client_secret)
            sia = nltk_sentiment_analyzer()

            all_posts: List[Dict[str, Any]] = []
            sentiments: List[float] = []

            for sub_name in ENRICHER_REDDIT_SUBREDDITS:
                subreddit = reddit.subreddit(sub_name)
                for submission in subreddit.search(symbol, sort="relevance", limit=50):
                    if submission.created_utc < cutoff:
                        continue
                    if upper_epoch is not None and submission.created_utc > upper_epoch:
                        continue
                    text = f"{submission.title} {submission.selftext}"
                    score = sia.polarity_scores(text)["compound"]
                    sentiments.append(score)
                    all_posts.append(
                        {
                            "title": submission.title,
                            "score": submission.score,
                            "comments": submission.num_comments,
                            "url": submission.url,
                            "sentiment": score,
                            "created_utc": submission.created_utc,
                        }
                    )

            if not all_posts:
                return {}

            # Sort by Reddit score descending, cap at max posts
            all_posts.sort(key=lambda p: p["score"], reverse=True)
            top_posts = all_posts[:ENRICHER_SOCIAL_MAX_POSTS]

            return {
                "mention_count": len(all_posts),
                "avg_sentiment": round(sum(sentiments) / len(sentiments), 4),
                "top_posts": [
                    {
                        "title": p["title"],
                        "score": p["score"],
                        "comments": p["comments"],
                        "url": p["url"],
                        "sentiment": p["sentiment"],
                        "created_utc": p["created_utc"],
                    }
                    for p in top_posts
                ],
            }
        except vendor_errors(*REDDIT_EXCEPTION_NAMES) as exc:
            logger.warning("WebDataEnricher: reddit sentiment failed for %s: %s", symbol, exc)
            return {}
