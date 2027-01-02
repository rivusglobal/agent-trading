"""Constants of ``rivus.core.market_data.clients``."""

# The set of asset classes the symbology layer recognises.
# A-share venue slug of ``ashare_equity:600519.SH`` style instrument ids.
ASHARE_VENUE = "ashare_equity"
ASSET_CLASS_CRYPTO = "crypto"
ASSET_CLASS_STOCK = "stock"
ASSET_CLASS_ASHARE = "a_share"

# Exchange suffixes that identify a Chinese A-share: Shanghai (.SH),
# Shenzhen (.SZ), Beijing (.BJ). Single source of truth for the suffix rule —
# ``rivus.core.market_data.fundamentals.constants`` re-exports this exact tuple so the
# fundamental-data layer's ``A_SHARE_SUFFIXES`` and the market-data layer's
# symbology never drift apart. The import direction is
# ``fundamental_data -> market_data``, so this module must not import from the fundamental-data
# adapters or ``rivus.entry.wiring.symbol_enrichment``.
A_SHARE_SUFFIXES = (".SZ", ".SH", ".BJ")

#: Frequencies whose vendor rows identify a SESSION, not an instant. They are
#: stamped at UTC midnight of the session date (the canonical daily grid,
#: ``BarGrid(Frequency("1d"), MarketCalendar.XNYS)``); intraday rows are genuine
#: instants and are converted, never re-stamped.
SESSION_DATED_FREQUENCIES = frozenset({"1d", "1w"})

# Tencent fqkline row cap per request; the vendor rejects `{"msg": "param error"}` above ~2000
# (live tested: 2000 succeeds, 2200+ fails), ~8 years of trading history.
ASHARE_HISTORY_COUNT = 2000

# 800 calendar days is at most ~560 trading sessions, safely under Tencent's 640-row
# silent-truncation cap; longer windows are split into consecutive requests.
ASHARE_MAX_REQUEST_SPAN_DAYS = 800

# Tushare bar/index venue slugs and instrument ID prefixes.
TUSHARE_ASHARE_VENUE = "tushare_ashare"
TUSHARE_INDEX_VENUE = "tushare_index"
TUSHARE_ASHARE_INSTRUMENT_PREFIX = f"{TUSHARE_ASHARE_VENUE}:"
TUSHARE_INDEX_INSTRUMENT_PREFIX = f"{TUSHARE_INDEX_VENUE}:"
TUSHARE_VENUES: frozenset[str] = frozenset({TUSHARE_ASHARE_VENUE, TUSHARE_INDEX_VENUE})
TUSHARE_INSTRUMENT_PREFIXES: tuple[str, ...] = (
    TUSHARE_ASHARE_INSTRUMENT_PREFIX,
    TUSHARE_INDEX_INSTRUMENT_PREFIX,
)
# Retained names for existing callers; prefer TUSHARE_VENUES / TUSHARE_INSTRUMENT_PREFIXES.
INTERNAL_TUSHARE_VENUES: frozenset[str] = TUSHARE_VENUES
INTERNAL_TUSHARE_INSTRUMENT_PREFIXES: tuple[str, ...] = TUSHARE_INSTRUMENT_PREFIXES
