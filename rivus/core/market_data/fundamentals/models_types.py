"""Small value types and enums of ``rivus.core.market_data.fundamentals.models``."""

from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass(frozen=True)
class EnrichmentBundle:
    """Typed container for a symbol's enrichment result."""

    symbol: str
    asset_class: str
    web_financial: Dict[str, Any] = field(default_factory=dict)
    price_history_summary: Dict[str, Any] = field(default_factory=dict)
    web_technicals: Dict[str, Any] = field(default_factory=dict)
    web_news: List[Dict[str, Any]] = field(default_factory=list)
    finnhub_news: List[Dict[str, Any]] = field(default_factory=list)
    macro: Dict[str, Any] = field(default_factory=dict)
    fear_greed: Dict[str, Any] = field(default_factory=dict)
    sector_data: Dict[str, Any] = field(default_factory=dict)
    institutional_data: Dict[str, Any] = field(default_factory=dict)
    social_media: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, object]:
        """Return the 10-key dict shape consumed by dict-based callers."""
        return {
            "web_financial": self.web_financial,
            "price_history_summary": self.price_history_summary,
            "web_technicals": self.web_technicals,
            "web_news": self.web_news,
            "finnhub_news": self.finnhub_news,
            "macro": self.macro,
            "fear_greed": self.fear_greed,
            "sector_data": self.sector_data,
            "institutional_data": self.institutional_data,
            "social_media": self.social_media,
        }


@dataclass(frozen=True)
class FundamentalsSnapshot:
    """The raw fundamentals dict from the yfinance adapter, all fields optional because
    yfinance returns partial dicts.
    """

    symbol: str
    data: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class MacroSnapshot:
    """Container for FRED macro indicators (fed_funds_rate, vix, etc.)."""

    series: Dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class NewsItem:
    """A single news article (gnews / finnhub)."""

    title: str
    published: str
    source: str
    url: str


@dataclass(frozen=True)
class SocialSnapshot:
    """Reddit + Twitter sentiment snapshot for a symbol."""

    reddit: Dict[str, Any] = field(default_factory=dict)
    twitter: Dict[str, Any] = field(default_factory=dict)
