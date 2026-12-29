"""Constants for the fundamental-data enricher."""

from enum import StrEnum

from pandas.errors import DataError, InvalidIndexError

from rivus.core.market_data.clients.constant import A_SHARE_SUFFIXES as A_SHARE_SUFFIXES


class SinaReportSource(StrEnum):
    """Sina ``CompanyFinanceService.getFinanceReport2022`` ``source`` param."""

    LRB = "lrb"
    FZB = "fzb"
    LLB = "llb"


# Failures of pure pandas/numpy computation on an already-fetched frame. Pandas errors that are
# not Value/Key/Index/Type errors (DataError, InvalidIndexError) are listed explicitly.
PANDAS_COMPUTE_ERRORS = (
    ArithmeticError,
    AttributeError,
    DataError,
    IndexError,
    InvalidIndexError,
    KeyError,
    TypeError,
    ValueError,
)

# Session cache TTL
ENRICHER_CACHE_TTL_SECONDS = 300  # 5 minutes

# HTTP timeout for all external calls
ENRICHER_TIMEOUT_SECONDS = 10

# yfinance price-history window
ENRICHER_PRICE_HISTORY_PERIOD = "1y"

# Point-in-time (as-of) enrichment: keys that are NOT reconstructable from
# free sources at a past date. enrich_as_of omits ONLY these and lists them
# under "_omitted_non_point_in_time" so the caller knows exactly what was
# withheld. A field is either populated (genuinely date-bounded) or in this
# tuple — never both, never a partial leak.
#
# Genuinely date-bounded (NOT in this tuple, so populated by enrich_as_of):
#   - finnhub_news (Finnhub _from/to window bounded to as_of)
#   - macro (FRED observation_end and realtime_start/end = as_of)
#   - social_media (Reddit bounded to as_of; Twitter sub-field empty because
#     the free API has no historical window — documented in TwitterAdapter)
ENRICHER_NON_POINT_IN_TIME_KEYS = (
    # yfinance .info/.financials are a current snapshot only.
    "web_financial",
    # gnews has no date filter.
    "web_news",
    # alternative.me Fear & Greed index is current-only.
    "fear_greed",
    # current institutional-holdings snapshot only.
    "institutional_data",
    # sector_data's relative-strength returns use a current (now-anchored)
    # window, not one bounded to as_of, so it is a soft look-ahead — omit it
    # until get_sector_etf_returns is date-parameterized.
    "sector_data",
)


class SocialScanStatus(StrEnum):
    """Why the social-mentions feed returned what it did: ``OK`` with zero mentions is
    distinct from ``NOT_CONFIGURED`` (no ingest secret). A store read failure raises.
    """

    OK = "ok"
    NOT_CONFIGURED = "not_configured"


class RedditEventKind(StrEnum):
    """Kind of Reddit event the Devvit app pushes."""

    POST = "post"
    COMMENT = "comment"
    POST_DELETE = "post_delete"
    COMMENT_DELETE = "comment_delete"


# Reddit social-mentions feed: events are PUSHED by the Rivus Devvit
# app from subreddits it is installed on and persisted from that install date.
# Not point-in-time, so never a backtest input.
SOCIAL_MENTION_SOURCE_REDDIT = "reddit"
# A cashtag ($AAPL, $BTC): 1-6 letters after "$", not followed by more word
# characters. Bare uppercase words are deliberately NOT matched — even when
# they are real catalog tickers ("IT", "ON", "ALL", "DD") they are usually
# English — so only explicit cashtags that resolve in the instrument catalog
# count as a mention.
SOCIAL_CASHTAG_PATTERN = r"(?<![\w$])\$([A-Za-z]{1,6})(?![\w])"
# Characters of post body kept as a snippet on each mention.
SOCIAL_MENTION_SNIPPET_CHARS = 280
SOCIAL_REDDIT_BASE_URL = "https://www.reddit.com"
SOCIAL_REDDIT_USER_AGENT = "WebDataEnricher/1.0"
# Store partition for the Reddit feed. Store keys allow only [A-Za-z0-9_%./-]
# (rivus.core.infra.storage.store.validate_store_key), so no ":" or "#". Three row families,
# each under its own prefix so a sweep can enumerate it:
# - mention row: "mention/<created_at %Y-%m-%dT%H%M%SZ>_<t3_/t1_ fullname>"
#   (the per-day reads query "mention/<ISO date>");
# - index row:   "id/<fullname>/<mention row key>", so a delete finds the row by id;
# - tombstone:   "deleted/<fullname>", which blocks a replayed create for that id.
SOCIAL_REDDIT_PARTITION = "SOCIAL#reddit"
SOCIAL_MENTION_KEY_PREFIX = "mention/"
SOCIAL_INDEX_KEY_PREFIX = "id/"
SOCIAL_TOMBSTONE_KEY_PREFIX = "deleted/"
SOCIAL_SORT_KEY_TIME_FORMAT = "%Y-%m-%dT%H%M%SZ"
# Rows and tombstones expire this long after ingestion. ``expires_at`` (epoch
# seconds) is stored inside the row content (checked on read) AND as the
# top-level ``rivus.core.infra.storage.store.STORE_TTL_ATTRIBUTE`` (the ``expires_at`` column),
# by which the store purge deletes expired rows.
SOCIAL_RETENTION_DAYS = 90
# Window read when the caller gives no ``since``.
SOCIAL_FEED_DEFAULT_LOOKBACK_DAYS = 7
# Ingest boundary (POST /api/integrations/reddit/events).
REDDIT_INGEST_SECRET_ENV = "REDDIT_INGEST_SECRET"
REDDIT_INGEST_MAX_EVENTS = 50
REDDIT_INGEST_MAX_BODY_BYTES = 64 * 1024
REDDIT_INGEST_MAX_CLOCK_SKEW_SECONDS = 300
# X-Rivus-Timestamp is epoch seconds; 12 digits reaches year 33658. Longer
# headers are rejected before int() so no unbounded integer reaches float math.
REDDIT_INGEST_MAX_TIMESTAMP_DIGITS = 12
REDDIT_ID_MAX_CHARS = 16
REDDIT_SUBREDDIT_MAX_CHARS = 21
REDDIT_TITLE_MAX_CHARS = 300
REDDIT_BODY_MAX_CHARS = 40_000
REDDIT_PERMALINK_MAX_CHARS = 512
# 2100-01-01T00:00:00Z. Rejects a millisecond timestamp sent as seconds.
REDDIT_CREATED_UTC_MAX = 4_102_444_800
REDDIT_FULLNAME_PATTERN = r"^t[13]_[a-z0-9]+$"
REDDIT_SUBREDDIT_PATTERN = r"^[A-Za-z0-9_]+$"
REDDIT_PERMALINK_PATTERN = r"^/r/[^\s]+$"
# Reddit fullname prefix per event kind: t3_ = link (post), t1_ = comment.
REDDIT_FULLNAME_PREFIX = {
    RedditEventKind.POST: "t3_",
    RedditEventKind.COMMENT: "t1_",
    RedditEventKind.POST_DELETE: "t3_",
    RedditEventKind.COMMENT_DELETE: "t1_",
}

# News fetch controls
ENRICHER_NEWS_MAX_RESULTS = 10
ENRICHER_NEWS_PERIOD = "7d"
# Lookback window (calendar days) for the Finnhub company-news query. Both the
# now-anchored default and the as-of-bounded path use this single window so the
# two code paths stay symmetric.
ENRICHER_NEWS_WINDOW_DAYS = 7
ENRICHER_FINNHUB_COMPANY_NEWS_URL = "https://finnhub.io/api/v1/company-news"

# Crypto Fear & Greed Index (alternative.me)
ENRICHER_FEAR_GREED_URL = "https://api.alternative.me/fng/"
ENRICHER_FEAR_GREED_LIMIT = 7

# FRED macro series (direct JSON REST API — no third-party SDK)
ENRICHER_FRED_OBSERVATIONS_URL = "https://api.stlouisfed.org/fred/series/observations"
ENRICHER_FRED_OBSERVATIONS_LIMIT = 10
ENRICHER_FRED_SERIES = {
    "fed_funds_rate": "DFF",
    "yield_curve_10y2y": "T10Y2Y",
    "vix": "VIXCLS",
    "cpi": "CPIAUCSL",
}

# GICS-like sector → SPDR sector ETF
ENRICHER_SECTOR_ETF_MAP = {
    "Technology": "XLK",
    "Healthcare": "XLV",
    "Financial Services": "XLF",
    "Financials": "XLF",
    "Consumer Cyclical": "XLY",
    "Communication Services": "XLC",
    "Energy": "XLE",
    "Consumer Defensive": "XLP",
    "Industrials": "XLI",
    "Real Estate": "XLRE",
    "Utilities": "XLU",
    "Basic Materials": "XLB",
}

# Social-media adapter controls
ENRICHER_REDDIT_SUBREDDITS = ["wallstreetbets", "cryptocurrency", "stocks"]
ENRICHER_SOCIAL_LOOKBACK_DAYS = 7
ENRICHER_SOCIAL_MAX_POSTS = 10

# Known crypto ticker → yfinance ticker mapping.
# Kept here (not only in rivus.core.market_data.clients.symbology) for backward
# compatibility with legacy imports; ``symbology.CRYPTO_SYMBOL_TO_YFINANCE``
# is the same dict (see re-export below).
ENRICHER_CRYPTO_SYMBOLS = {
    "BTC": "BTC-USD",
    "ETH": "ETH-USD",
    "SOL": "SOL-USD",
    "DOGE": "DOGE-USD",
    "ADA": "ADA-USD",
    "XRP": "XRP-USD",
    "DOT": "DOT-USD",
    "AVAX": "AVAX-USD",
    "LINK": "LINK-USD",
    "SHIB": "SHIB-USD",
    "ATOM": "ATOM-USD",
    "UNI": "UNI-USD",
    "LTC": "LTC-USD",
    "BCH": "BCH-USD",
    "ETC": "ETC-USD",
    "AAVE": "AAVE-USD",
    "COMP": "COMP-USD",
    "PEPE": "PEPE-USD",
    "BNB": "BNB-USD",
    "SUI": "SUI-USD",
    "TIA": "TIA-USD",
    "POL": "POL-USD",
}

# Ban-safe sources only: no
# EastMoney, no akshare. HTTP timeout shared across all three sources —
# distinct from ``ENRICHER_TIMEOUT_SECONDS`` because this is a different SLA
# (Sina/THS reference implementations use 15s).
ASHARE_FUND_TIMEOUT_SECONDS = 15

# Tencent qt.gtimg.cn realtime quote + valuation line (GBK, ``~``-separated).
ASHARE_TENCENT_QUOTE_URL_TEMPLATE = "https://qt.gtimg.cn/q={code}"

# Field indices (0-based, split on "~"), verified against a live-captured
# qt.gtimg.cn response for sh600519 (see a-stock-data SKILL.md §1.2).
ASHARE_TENCENT_FIELD_NAME = 1
ASHARE_TENCENT_FIELD_PRICE = 3
ASHARE_TENCENT_FIELD_TURNOVER_PCT = 38
ASHARE_TENCENT_FIELD_PE_TTM = 39
ASHARE_TENCENT_FIELD_MCAP_YI = 44
ASHARE_TENCENT_FIELD_FLOAT_MCAP_YI = 45
ASHARE_TENCENT_FIELD_PB = 46
ASHARE_TENCENT_FIELD_PE_STATIC = 52
ASHARE_TENCENT_MIN_FIELD_COUNT = 53

# Tencent's quote text takes the shape ``v_sh600519="...";`` (optionally with
# a trailing newline) — same envelope grammar as the market-data quote
# adapter's private parser, redeclared here (module-private there) for this
# module's own valuation-field parse target.
ASHARE_TENCENT_VALUE_PREFIX_SEPARATOR = '="'
ASHARE_TENCENT_VALUE_SUFFIX_CHARS = '";\n'
ASHARE_TENCENT_FIELD_SEPARATOR = "~"

# Sina financial-statement (三表) endpoint.
SINA_FINANCE_REPORT_URL = (
    "https://quotes.sina.cn/cn/api/openapi.php/CompanyFinanceService.getFinanceReport2022"
)
SINA_STATEMENT_NUM_PERIODS = 8
SINA_REPORT_TYPE = "0"
SINA_REPORT_PAGE = "1"

# Synthetic key suffix for a line item's year-over-year companion value
# (``item_tongbi``), appended to the raw Chinese ``item_title`` key.
SINA_TONGBI_SUFFIX = "_yoy"

# 同花顺 consensus EPS forecast table (basic.10jqka.com.cn/new/{code}/worth.html).
THS_WORTH_URL_TEMPLATE = "https://basic.10jqka.com.cn/new/{code}/worth.html"
THS_REFERER = "https://basic.10jqka.com.cn/"
THS_USER_AGENT = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"

# Marker columns identifying the EPS-consensus table among the ~30 tables on
# the worth.html page (the net-profit consensus table shares the same column
# names, so this marker alone doesn't disambiguate — the parser also relies
# on document order: the EPS table appears before the net-profit table).
THS_EPS_TABLE_MARKER_COLUMNS = ("预测机构数", "均值")
THS_EPS_COLUMN_YEAR = "年度"
THS_EPS_COLUMN_ANALYST_COUNT = "预测机构数"
THS_EPS_COLUMN_MIN = "最小值"
THS_EPS_COLUMN_MEAN = "均值"
THS_EPS_COLUMN_MAX = "最大值"
