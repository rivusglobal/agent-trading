"""Small value types and enums of ``rivus.core.market_data.fundamentals``."""

from dataclasses import dataclass
from datetime import datetime

from rivus.core.market_data.fundamentals.constants import SocialScanStatus


@dataclass(frozen=True)
class SocialMention:
    """A single (post, symbol) mention with per-post VADER sentiment (compound, [-1, 1], not
    finance-tuned).

    Only installed subreddits from install date; deleted posts are retained. Not
    point-in-time: NEVER a backtest input. ``created_at`` is aware UTC.
    """

    symbol: str
    source: str
    subreddit: str
    title: str
    text: str
    sentiment: float
    score: int
    num_comments: int
    created_at: datetime
    url: str


@dataclass(frozen=True)
class SocialMentionScan:
    """Mentions plus the status that explains them."""

    status: SocialScanStatus
    mentions: tuple[SocialMention, ...]
    detail: str
