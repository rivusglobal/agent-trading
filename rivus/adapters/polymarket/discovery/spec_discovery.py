"""PolymarketSpecDiscovery — 3-tier spec resolution (Gamma API → cache → seed)."""

from __future__ import annotations

import dataclasses
import io
import json
import logging
import re
import time
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from functools import partial
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, cast

import pandas as pd
import requests
from botocore.exceptions import NoCredentialsError

from rivus.adapters.local.period_cache_coordinator import PeriodCacheCoordinator
from rivus.adapters.polymarket.discovery.errors import FeeScheduleSampleMismatchError
from rivus.adapters.polymarket.discovery.fee_schedule_parser import parse_gamma_fee_schedule
from rivus.adapters.polymarket.discovery.intraday_backfill_disposition import (
    IntradayBackfillDisposition,
)
from rivus.adapters.polymarket.discovery.intraday_backfill_outcome import IntradayBackfillOutcome
from rivus.adapters.polymarket.discovery.types import (
    GammaDateFetchResult,
    GammaMarketTokens,
    GammaSeriesWalk,
    GammaSeriesWalkTermination,
)
from rivus.adapters.polymarket.discovery.universe_types import ConditionResolutionTally
from rivus.adapters.polymarket.instrument_prefix import EVENT_PREFIX as EVENT_INSTRUMENT_PREFIX
from rivus.adapters.polymarket.instrument_prefix import POLYMARKET_PREFIX
from rivus.adapters.polymarket.market_data.client import GAMMA_API_URL, PolymarketDataClient
from rivus.adapters.polymarket.market_data.errors import PolymarketMalformedMessageError
from rivus.adapters.polymarket.market_data.intraday_backfill_source import (
    PolymarketIntradayBackfillSource,
    date_to_period,
    table_to_specs,
)
from rivus.adapters.polymarket.market_data.normalizer import _parse_polymarket_timestamp
from rivus.adapters.polymarket.market_data.venue_resolution import parse_gamma_venue_resolution
from rivus.adapters.polymarket.resolution_stage import (
    DURABLE_CACHE_WRITE_ERRORS,
    is_readonly_storage_denial,
    warm_durable_fee_schedules,
)
from rivus.core.infra.storage.base import StorageBackend, StorageWriteConflictError
from rivus.core.market_data.bar_stream.trade_print_screen import safe_log_text
from rivus.core.market_data.errors.code import stored_class_name
from rivus.core.market_data.fetch.coalescer import coalesce_fetch
from rivus.core.market_data.fetch.retry import parse_retry_after_seconds
from rivus.core.market_data.fetch.types import CoalesceFetchSteps
from rivus.core.market_data.intraday.types import IntradayProbeWindow
from rivus.core.market_data.paths import get_rivus_runtime_dir
from rivus.core.prediction_markets.contracts.prediction_contract_spec import (
    INTRADAY_UPDOWN_SLUG_RE,
    PredictionContractSpec,
    direction_window_start,
)
from rivus.core.prediction_markets.contracts.prediction_venue_services import (
    MarketNotLookedUpError,
)
from rivus.core.prediction_markets.contracts.types import PredictionContractSubtype
from rivus.core.prediction_markets.data.word_match import contains_any_word
from rivus.core.prediction_markets.discovery.constant import GAMMA_API_HOST as GAMMA_API_HOST
from rivus.core.prediction_markets.discovery.errors import (
    GammaNoUsableMarketsError,
    GenericEventLifeRefusedError,
    IntradayBackfillUnconfirmedAfterMaxAttemptsError,
)
from rivus.core.prediction_markets.discovery.generic_event_life import life_from_venue_close
from rivus.core.prediction_markets.discovery.has_empty_contract_life import has_empty_contract_life
from rivus.core.prediction_markets.discovery.historical_spec_catalog import HistoricalSpecCatalog
from rivus.core.prediction_markets.discovery.prediction_contract_serialization import (
    row_to_spec,
    spec_to_row,
)
from rivus.core.prediction_markets.discovery.types import (
    ConditionSpecs,
    IntradayBackfillRange,
    SkippedIntradayDate,
    SpecDiscoveryConfig,
)
from rivus.core.prediction_markets.discovery.venue_fee_schedule_store import VenueFeeScheduleStore
from rivus.core.trading.engine.direction_settlement import is_venue_settled_event_contract
from rivus.core.trading.engine.fee.errors import FeeScheduleMissingError
from rivus.core.trading.engine.venue.fee_schedule import VenueFeeSchedule

logger = logging.getLogger(__name__)


CACHE_KEY = "polymarket_specs.parquet"
CACHE_MTIME_KEY = "polymarket_specs.parquet.mtime"
# Durable "a full-history Gamma sweep completed at T" marker for `load_catalog`
# (raw-document tiering applied to the catalog sweep). The sweep's own output is
# already persisted into `HistoricalSpecCatalog` on S3, so the cold tier needs
# no second payload copy -- only the timestamp that says the S3 catalog is
# fresh enough to serve directly. Suffixed with ``include_closed`` so the two
# variants can never satisfy each other's freshness check.
CATALOG_REFRESH_MTIME_KEY_PREFIX = "polymarket_catalog_refresh"
_CATALOG_REFRESH_CLAIM_PK = "polymarket-catalog-refresh-claim"
POLYMARKET_EVENT_URL = "https://polymarket.com/event"
_GAMMA_RATE_LIMIT_MAX_ATTEMPTS = 4
_GAMMA_RATE_LIMIT_BASE_SLEEP_SECONDS = 1.0
_GAMMA_RATE_LIMIT_MAX_SLEEP_SECONDS = 30.0
_GAMMA_TRANSIENT_STATUS_BACKOFF: tuple[float, ...] = (0.5, 1.5, 4.0)
# Gamma's /events endpoint silently truncates any larger `limit` to this many
# events per page. Requesting more and advancing `offset` by the requested size
# skips everything past the cap.
GAMMA_EVENTS_MAX_PAGE_SIZE = 100
# Condition ids per Gamma ``/markets?condition_ids=`` request: 66-char ids keep
# the query string ~3.5KB, well inside common URL limits.
GAMMA_CONDITION_IDS_BATCH_SIZE = 50
# Slugs per Gamma ``/markets?slug=`` request: event slugs run ~100 chars each.
GAMMA_SLUG_BATCH_SIZE = 20
_CONDITION_SUFFIX_KEY = re.compile(r"(?P<slug>.+)-[0-9a-f]{8}")
_ROLLING_DIRECTION_ID = re.compile(
    POLYMARKET_PREFIX
    + r"(?P<underlying>[A-Z0-9]+)-DIR-(?P<minutes>\d+)min-(?P<expiry>\d{8}T\d{4}Z)"
)
# Every id but an event's ends with its end: a direction id with the minute, others with the day.
_END_IN_ID = re.compile(POLYMARKET_PREFIX + r"(?!event:).+-(?P<day>\d{8})(?:T(?P<minute>\d{4})Z)?")
# ``reason`` of a market fetch_specs_for_conditions excludes for having no endDate.
GAMMA_EXCLUDED_NO_END_DATE_REASON = "no_end_date"


def end_named_by_id(instrument_id: str) -> Optional[datetime]:
    """When the market of this id ends, or ``None`` for an id without a date. An id that names
    only a day ends when that day is over (UTC)."""
    named = _END_IN_ID.fullmatch(instrument_id)
    if named is None:
        return None
    day = datetime.strptime(named["day"], "%Y%m%d").replace(tzinfo=timezone.utc)
    if named["minute"] is None:
        return day + timedelta(days=1)
    return day + timedelta(hours=int(named["minute"][:2]), minutes=int(named["minute"][2:]))


def _format_gamma_timestamp(value: datetime) -> str:
    """Format a UTC datetime as the ISO-8601 ``Z`` form Gamma date filters accept."""
    return value.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _gamma_rate_limit_sleep_seconds(response: requests.Response, attempt: int) -> float:
    retry_after = parse_retry_after_seconds(response.headers.get("Retry-After"))
    if retry_after is not None:
        return min(retry_after, _GAMMA_RATE_LIMIT_MAX_SLEEP_SECONDS)
    return min(
        _GAMMA_RATE_LIMIT_BASE_SLEEP_SECONDS * (2**attempt),
        _GAMMA_RATE_LIMIT_MAX_SLEEP_SECONDS,
    )


def _require_session(session: Optional[requests.Session]) -> requests.Session:
    if session is None:
        raise RuntimeError("Polymarket client is not connected; HTTP session is None.")
    return session


def _get_gamma_with_retry(
    session: Optional[requests.Session],
    url: str,
    *,
    params: Dict[str, Any],
    label: str,
) -> requests.Response:
    """GET a Gamma endpoint with bounded retry for transient throttling.

    Exhausted 429s are returned, not raised, so the caller's fail-loud path decides.
    """
    active_session = _require_session(session)
    for attempt in range(_GAMMA_RATE_LIMIT_MAX_ATTEMPTS):
        try:
            resp = active_session.get(url, params=params, timeout=30)
        except (requests.exceptions.ReadTimeout, requests.exceptions.ConnectionError) as exc:
            if attempt + 1 == _GAMMA_RATE_LIMIT_MAX_ATTEMPTS:
                logger.warning("gamma_get_with_retry_exhausted", extra={"url": url, "label": label})
                raise TimeoutError(f"{label} failed after {attempt + 1} attempt(s): {exc}") from exc
            time.sleep(_GAMMA_TRANSIENT_STATUS_BACKOFF[attempt])
            continue

        status_code = resp.status_code
        if not isinstance(status_code, int):
            return resp
        if status_code >= 500:
            if attempt + 1 == _GAMMA_RATE_LIMIT_MAX_ATTEMPTS:
                logger.warning("gamma_get_with_retry_exhausted", extra={"url": url, "label": label})
                raise TimeoutError(f"{label} failed after {attempt + 1} attempt(s): {status_code}")
            time.sleep(_GAMMA_TRANSIENT_STATUS_BACKOFF[attempt])
            continue
        if status_code != 429:
            return resp
        if attempt + 1 == _GAMMA_RATE_LIMIT_MAX_ATTEMPTS:
            return resp
        time.sleep(_gamma_rate_limit_sleep_seconds(resp, attempt))
    raise AssertionError("bounded Gamma 429 retry loop exited without a response")


#: Closed reasons a Gamma market is skipped by ``_resolve_conditions`` (standing order 13).
SKIP_FEE_SCHEDULE_MALFORMED = "fee_schedule_malformed"
SKIP_INSTRUMENT_CONFLICT = "instrument_conflict"
SKIP_INCONSISTENT_CONTRACT_LIFE = "inconsistent_contract_life"


#: Bound on the (instrument id, reason) pairs remembered by ``_log_inconsistent_contract_life``.
_INCONSISTENT_LIFE_LOGGED_CAP = 2000
_inconsistent_life_logged: set[tuple[str, str]] = set()


def _log_inconsistent_contract_life(spec: PredictionContractSpec) -> None:
    """Warn once per (instrument id, reason) per process: a stale recurring market is re-seen on
    every discovery poll. At the cap the memory is cleared, so a long-lived process repeats a
    warning rather than ever dropping one unseen."""
    key = (spec.instrument_id, SKIP_INCONSISTENT_CONTRACT_LIFE)
    if key in _inconsistent_life_logged:
        return
    if len(_inconsistent_life_logged) >= _INCONSISTENT_LIFE_LOGGED_CAP:
        _inconsistent_life_logged.clear()
    _inconsistent_life_logged.add(key)
    logger.warning(
        "polymarket_spec_inconsistent_contract_life",
        extra={
            "instrument_id": spec.instrument_id,
            "market_start": spec.market_start.isoformat(),
            "expiry": spec.expiry.isoformat(),
        },
    )


#: Condition ids named in one skip warning (the count is always logged in full).
_SKIPPED_CONDITIONS_LOG_CAP = 50
_SKIPPED_CONDITION_ID_MAX_CHARS = 100


def _printable_condition_id(condition_id: str) -> str:
    """A Gamma-supplied condition id made safe to carry in an answer: printable and bounded."""
    cleaned = "".join(c if c.isprintable() else "?" for c in condition_id)
    return cleaned[:_SKIPPED_CONDITION_ID_MAX_CHARS]


def _raise_on_spec_conflict(
    held: Optional[PredictionContractSpec], spec: PredictionContractSpec
) -> None:
    """Raise if ``held`` has ``spec``'s ``instrument_id`` but another condition or tokens.

    Condition ids compare case-insensitively (hex); token ids exactly. A token
    mismatch means the bar source (reading ``held``) and the caller (holding
    ``spec``) would price different tokens under one instrument.
    """
    if held is None:
        return
    if held.condition_id.lower() != spec.condition_id.lower():
        raise ValueError(
            f"Conditions {held.condition_id} and {spec.condition_id} both map to "
            f"instrument_id {spec.instrument_id}; refusing to collapse two markets into one."
        )
    if (held.yes_token_id, held.no_token_id) != (spec.yes_token_id, spec.no_token_id):
        raise ValueError(
            f"instrument_id {spec.instrument_id} (condition {spec.condition_id}) has tokens "
            f"yes={held.yes_token_id} no={held.no_token_id} in one spec and "
            f"yes={spec.yes_token_id} no={spec.no_token_id} in the other."
        )


def _merge_specs_best_effort(
    storage: StorageBackend,
    specs: List[PredictionContractSpec],
    *,
    best_effort: bool = True,
) -> None:
    """Write freshly-fetched ``specs`` into the durable historical catalog.

    ``best_effort=True`` (default) is for paper/live engines, whose Batch tasks may read this
    catalog but not write it: the write only warms the cache (the caller already holds
    ``specs``), so a read-only refusal is logged instead of killing the engine. So is a process
    with no storage credentials at all (a sandboxed engine has them stripped, so it holds no
    grant on the catalog). Every other error propagates.

    ``best_effort=False`` is for trusted callers whose write is load-bearing (read-after-write
    catalog refreshes and trusted-parent universe backfills): failure must raise, not silently
    leave stale data.

    ``HistoricalSpecCatalog.merge`` raises ``ValueError`` for ``expiry`` not after
    ``market_start``; that is never swallowed (callers pre-filter, so it is a bug).
    """
    if not best_effort:
        HistoricalSpecCatalog(storage_backend=storage).merge(specs)
        return

    try:
        HistoricalSpecCatalog(storage_backend=storage).merge(specs)
    except NoCredentialsError as exc:
        logger.warning(
            "historical_spec_catalog_merge_failed",
            extra={"spec_count": len(specs), "error": stored_class_name(exc)},
        )
    except DURABLE_CACHE_WRITE_ERRORS as exc:
        if not is_readonly_storage_denial(exc):
            raise
        logger.warning(
            "historical_spec_catalog_merge_skipped",
            extra={"spec_count": len(specs), "error": stored_class_name(exc)},
        )


# Whole-word bounds for an underlying code in a question. Letters and digits glue a word
# ("Hegseth", "ETH2", "BTC15M" are not ETH/BTC); "_", "-", "/" and "$" separate ("eth_usd",
# "ETH-USD", "$SOL"); a plural "s" is allowed ("ETHs"). Version forms are not aliased: no real
# Polymarket title carries ETH2 or BTC15M (15-minute markets are "Bitcoin Up or Down - ..." with
# slug btc-updown-15m-<ts>), and ETH2 is the staking token, not the ETH price.
_WORD_START = r"(?<![a-z0-9])"
_WORD_END = r"s?(?![a-z0-9])"

# Reject markets that are clearly not binary threshold/direction contracts.
# "between"/"range" → price-bracket neg-risk groups (not a single binary).
# "dip"/"drop" → crash-event style ("will BTC dip below $X") — not price threshold.
# "dominance" → BTC dominance metrics (not BTC price).
# "hashrate"/"hashprice" → mining metrics.
# NOTE: "below" and "under" are NOT rejected here — they appear in legitimate
# threshold_below contracts ("Will BTC close below $102K?") and are handled
# by _THRESHOLD_BELOW instead.
_REJECT_PATTERN = re.compile(
    r"\b(between|range|dip|drop|dominance|hashrate|hashprice)\b",
    re.IGNORECASE,
)

# Match threshold-above contracts:
#   Legacy verb style:  "Bitcoin reach $110,000" / "ETH hit $5K"
#   Simple "above":     "Bitcoin above $97,000 on May 9?"
#   Close-above:        "Will BTC close above $106K on May 16?"
#   Greater-than:       "Will the price of Bitcoin be greater than $108K?"
_THRESHOLD_ABOVE = re.compile(
    _WORD_START
    + r"(?P<underlying>bitcoin|btc|ethereum|eth|btcusdt|btcusd|ethusd|ethusdt)"
    + _WORD_END
    + r".{0,60}?"
    r"(?:reach|hit|exceed|top|surpass|cross|break|above|close\s+above|greater\s+than)\s*"
    r"\$?(?P<strike>[\d,]+(?:\.\d+)?)\s*(?P<unit>[kKmM])?\b",
    re.IGNORECASE,
)

# Match threshold-below contracts:
#   Simple "below":     "Ethereum below $1,800 on May 9?"
#   Under, as in "BTC under $80K by year end?"
#   Close-below:        "Will BTC close below $102K on May 16?"
#   Less-than:          "Will the price of Bitcoin be less than $93K?"
_THRESHOLD_BELOW = re.compile(
    _WORD_START
    + r"(?P<underlying>bitcoin|btc|ethereum|eth|btcusdt|btcusd|ethusd|ethusdt)"
    + _WORD_END
    + r".{0,60}?"
    r"(?:below|under|close\s+below|less\s+than)\s*"
    r"\$?(?P<strike>[\d,]+(?:\.\d+)?)\s*(?P<unit>[kKmM])?\b",
    re.IGNORECASE,
)

_ATH_PATTERN = re.compile(
    r"(?:all[-\s]?time\s+high|\bath\b|new\s+high)",
    re.IGNORECASE,
)

# Match direction-style contracts:
#   Verb-prefixed:      "go up", "increase", "be higher", "up next", "go down",
#                       "decrease", "be lower"
#   Up-or-down style:   "Bitcoin Up or Down on May 5?" / "Ethereum Up or Down
#                       this week?" / "Solana Up or Down - ... 8:00PM-8:05PM ET"
# Longer names first so ``solana`` / ``dogecoin`` / ``hyperliquid`` win over
# the short tickers.
_DIRECTION_PATTERN = re.compile(
    _WORD_START + r"(?P<underlying>bitcoin|ethereum|solana|dogecoin|hyperliquid|"
    r"btcusdt|btcusd|ethusdt|ethusd|btc|eth|sol|xrp|doge|bnb|hype)" + _WORD_END + r".{0,60}?"
    r"(?P<direction>go\s+up|increase|be\s+higher|up\s+next|up\s+or\s+down"
    r"|go\s+down|decrease|be\s+lower)",
    re.IGNORECASE,
)

# Extract a timeframe in minutes from a direction-contract title.
# Matches patterns like "5 minutes", "10 min", "15m", "next 5m".
# Do not treat the "m" in AM/PM clock labels as minutes ("8:10PM-8:15PM ET").
_DURATION_PATTERN = re.compile(
    r"\b(?:next\s+)?(\d+)\s*(?:minutes?|mins?|m(?![ap]m))\b",
    re.IGNORECASE,
)

_INTRADAY_UPDOWN_SLUG = INTRADAY_UPDOWN_SLUG_RE

_UNDERLYING_TOKEN = re.compile(r"^[A-Z][A-Z0-9]{0,15}$")

_UNDERLYING_NORMALIZE = {
    "bitcoin": "BTC",
    "btc": "BTC",
    "btcusdt": "BTC",
    "btcusd": "BTC",
    "ethereum": "ETH",
    "eth": "ETH",
    "ethusd": "ETH",
    "ethusdt": "ETH",
    "solana": "SOL",
    "sol": "SOL",
    "xrp": "XRP",
    "dogecoin": "DOGE",
    "doge": "DOGE",
    "bnb": "BNB",
    "hyperliquid": "HYPE",
    "hype": "HYPE",
}


def _intraday_updown_slug_prefix(underlying: str) -> str:
    """Derive ``btc-updown`` from any worldview underlying — no coin allowlist."""
    symbol = str(underlying).strip().upper()
    if _UNDERLYING_TOKEN.fullmatch(symbol) is None:
        raise ValueError(f"Invalid intraday direction underlying: {underlying!r}")
    return f"{symbol.lower()}-updown"


def _intraday_updown_series_slug(underlying: str, duration_minutes: int) -> str:
    """Derive ``btc-up-or-down-15m`` from any coin and duration — no allowlist."""
    prefix = _intraday_updown_slug_prefix(underlying)
    coin = prefix.removesuffix("-updown")
    if duration_minutes <= 0:
        raise ValueError(f"duration_minutes must be positive, got {duration_minutes}")
    return f"{coin}-up-or-down-{duration_minutes}m"


def _resolve_underlying(raw: str) -> Optional[str]:
    """Map a captured title token to a ticker. Unknown tickers pass through."""
    key = str(raw).strip().lower()
    if not key:
        return None
    mapped = _UNDERLYING_NORMALIZE.get(key)
    if mapped is not None:
        return mapped
    symbol = key.upper()
    if _UNDERLYING_TOKEN.fullmatch(symbol) is None:
        return None
    return symbol


#: Closed reason for a UTC date the intraday backfill gave up on (no raw worker text).
INTRADAY_DATE_SKIP_UNCONFIRMED_EMPTY = "unconfirmed_empty_after_max_attempts"


@dataclasses.dataclass(frozen=True)
class _GammaSpecInput:
    """One Gamma market row with the fields every typed-crypto parse arm reads."""

    raw: Mapping[str, object]
    question: str
    slug: str
    tokens: GammaMarketTokens
    end_date: datetime
    market_start: datetime


def _gamma_spec_window(raw: Mapping[str, object]) -> tuple[datetime, datetime]:
    """``(end_date, market_start)`` of a Gamma row, both timezone-aware (UTC when naive).

    The row must carry an ``endDate`` (``_filter_market`` admits no row without one).
    """
    end_date = _parse_polymarket_timestamp(cast(str, raw["endDate"]))
    if end_date.tzinfo is None:
        end_date = end_date.replace(tzinfo=timezone.utc)

    start_date_raw = cast(Optional[str], raw.get("startDate"))
    if start_date_raw:
        market_start = _parse_polymarket_timestamp(start_date_raw)
        if market_start.tzinfo is None:
            market_start = market_start.replace(tzinfo=timezone.utc)
    else:
        market_start = datetime(1970, 1, 1, tzinfo=timezone.utc)
    return end_date, market_start


def _typed_crypto_spec(row: _GammaSpecInput) -> Optional[PredictionContractSpec]:
    """The typed crypto spec (threshold/ATH/direction) for a row, or None for the generic parse.

    The first pattern that matches the title decides: when that arm cannot build a spec (an
    unknown underlying, an unparseable strike) the row falls to the generic event parse; later
    patterns are not tried.
    """
    question = row.question
    # Reject range/dip/dominance/hashrate markets from typed crypto parsing
    # first. They can still be valid generic Polymarket event contracts.
    if _REJECT_PATTERN.search(question):
        logger.debug("Reject regex matched on title: %s", question)
        return None

    match = _THRESHOLD_ABOVE.search(question)
    if match is not None:
        return _threshold_spec(row, match, below=False)

    match_below = _THRESHOLD_BELOW.search(question)
    if match_below is not None:
        return _threshold_spec(row, match_below, below=True)

    if _ATH_PATTERN.search(question):
        return _ath_spec(row)

    slug_match = _INTRADAY_UPDOWN_SLUG.fullmatch(row.slug)
    if slug_match is not None:
        return _direction_spec(
            row, slug_match.group("coin").upper(), int(slug_match.group("duration"))
        )

    dir_match = _DIRECTION_PATTERN.search(question)
    if dir_match is not None:
        underlying = _resolve_underlying(dir_match.group("underlying").lower())
        if underlying is None:
            return None
        dur_match = _DURATION_PATTERN.search(question) or _DURATION_PATTERN.search(row.slug)
        return _direction_spec(row, underlying, int(dur_match.group(1)) if dur_match else None)

    logger.debug("No threshold_above/below/ATH/direction match on title: %s", question)
    return None


def _threshold_spec(
    row: _GammaSpecInput, match: re.Match[str], *, below: bool
) -> Optional[PredictionContractSpec]:
    """A ``threshold_above`` / ``threshold_below`` spec from a title match, or None."""
    underlying = _resolve_underlying(match.group("underlying").lower())
    if underlying is None:
        return None

    strike_str = match.group("strike").replace(",", "")
    unit = (match.group("unit") or "").lower()
    try:
        strike = Decimal(strike_str)
    except (InvalidOperation, ValueError):
        logger.warning(
            "Could not parse below-strike from %s" if below else "Could not parse strike from %s",
            row.question,
        )
        return None
    if unit == "k":
        strike = strike * Decimal("1000")
    elif unit == "m":
        strike = strike * Decimal("1000000")

    side = "BELOW-" if below else ""
    instrument_id = (
        f"polymarket:{underlying}-"
        f"{_format_strike_for_id(strike)}-{side}"
        f"{row.end_date.strftime('%Y%m%d')}"
    )
    if below:
        return PredictionContractSpec(
            instrument_id=instrument_id,
            venue="polymarket",
            condition_id=row.tokens.condition_id,
            yes_token_id=row.tokens.yes_token,
            no_token_id=row.tokens.no_token,
            underlying=underlying,
            strike_usd=strike,
            expiry=row.end_date,
            contract_subtype="threshold_below",
        )
    return PredictionContractSpec(
        instrument_id=instrument_id,
        venue="polymarket",
        condition_id=row.tokens.condition_id,
        yes_token_id=row.tokens.yes_token,
        no_token_id=row.tokens.no_token,
        underlying=underlying,
        strike_usd=strike,
        expiry=row.end_date,
        contract_subtype="threshold_above",
        market_start=row.market_start,
    )


def _ath_spec(row: _GammaSpecInput) -> Optional[PredictionContractSpec]:
    """An ``ath`` spec for a title naming a known underlying, or None."""
    # Identify underlying explicitly (the ATH regex doesn't capture it).
    underlying = None
    for raw_name, sym in _UNDERLYING_NORMALIZE.items():
        if contains_any_word(row.question, raw_name, f"{raw_name}s"):
            underlying = sym
            break
    if underlying is None:
        return None
    return PredictionContractSpec(
        instrument_id=f"polymarket:{underlying}-ATH-{row.end_date.strftime('%Y%m%d')}",
        venue="polymarket",
        condition_id=row.tokens.condition_id,
        yes_token_id=row.tokens.yes_token,
        no_token_id=row.tokens.no_token,
        underlying=underlying,
        strike_usd=None,
        expiry=row.end_date,
        contract_subtype="ath",
        market_start=row.market_start,
    )


def _direction_spec(
    row: _GammaSpecInput, underlying: str, duration_minutes: Optional[int]
) -> PredictionContractSpec:
    """A ``direction`` spec; ``duration_minutes`` None keeps the raw startDate market start."""
    dur_segment = f"-{duration_minutes}min" if duration_minutes is not None else ""
    instrument_id = (
        f"polymarket:{underlying}-DIR{dur_segment}-{row.end_date.strftime('%Y%m%dT%H%MZ')}"
    )
    # A rotating direction contract is only active
    # for its final question window ``[expiry - duration, expiry)``, so
    # derive market_start from expiry - duration rather than Gamma's raw
    # startDate (which can be hours early). The identical normalization
    # runs at the catalog deserialization boundary (``row_to_spec``) so
    # historical catalogs and freshly discovered specs behave the same.
    # Direction contracts without a parsed duration keep the raw
    # startDate-derived market_start.
    direction_market_start = (
        direction_window_start(row.end_date, duration_minutes)
        if duration_minutes is not None and duration_minutes > 0
        else row.market_start
    )
    return PredictionContractSpec(
        instrument_id=instrument_id,
        venue="polymarket",
        condition_id=row.tokens.condition_id,
        yes_token_id=row.tokens.yes_token,
        no_token_id=row.tokens.no_token,
        underlying=underlying,
        strike_usd=None,
        expiry=row.end_date,
        contract_subtype=PredictionContractSubtype.DIRECTION,
        duration_minutes=duration_minutes,
        market_start=direction_market_start,
        question=row.question,
        slug=row.slug,
        event_url=f"{POLYMARKET_EVENT_URL}/{row.slug}" if row.slug else None,
        outcome_labels=_parse_outcome_labels(row.raw),
        category=_parse_category(row.raw),
        tags=_parse_tags(row.raw),
        liquidity_usd=_parse_optional_decimal(row.raw.get("liquidity")),
        volume_usd=_parse_optional_decimal(row.raw.get("volume")),
    )


def _flatten_event_markets(event: dict, fallback_slug: str) -> List[Dict[str, Any]]:
    """An event's nested markets, each inheriting the event's question/slug/dates when blank."""
    flat: List[Dict[str, Any]] = []
    for market in event.get("markets") or []:
        raw = dict(market)
        if not raw.get("question"):
            raw["question"] = event.get("title") or event.get("question")
        if not raw.get("slug"):
            raw["slug"] = event.get("slug") or fallback_slug
        if not raw.get("endDate"):
            raw["endDate"] = event.get("endDate")
        if not raw.get("startDate"):
            raw["startDate"] = event.get("startDate")
        flat.append(raw)
    return flat


def _overlay_unexpired(
    by_instrument: dict[str, PredictionContractSpec],
    specs: List[PredictionContractSpec],
    now: datetime,
) -> None:
    """Put every spec that has not expired into ``by_instrument``, replacing same-id entries."""
    for spec in specs:
        if spec.expiry > now:
            by_instrument[spec.instrument_id] = spec


class PolymarketSpecDiscovery:
    """Discover live Polymarket crypto ladder contracts.

    Seed specs are always merged as a baseline so that research instruments
    added to ``spec_seed.json`` are available regardless of what the live API
    returns. API/cache results take precedence over seed on instrument_id
    collision. Resolution for the override layer in ``load()``:

    1. **Cache fresh** (within TTL) → seed + cache merged, filter expired.
    2. **API** → seed + API merged, filter expired; cache written atomically.
    3. **Cache stale** (API failed) → seed + stale cache merged, filter expired.
    4. **Seed only** (all tiers failed) → seed filtered for expiry.
    """

    def __init__(
        self,
        client: PolymarketDataClient,
        storage_backend: StorageBackend,
        config: SpecDiscoveryConfig,
        seed_path: Path,
        hot_root: Path | None = None,
    ) -> None:
        self._client = client
        self._storage = storage_backend
        self._config = config
        self._seed_path = Path(seed_path)
        # Tiered local-disk/S3 coordinator driving the date-windowed
        # intraday backfill cache (`PolymarketIntradayBackfillSource`). The
        # hot tier is a fixed, process-local path under the runtime dir --
        # deterministic so a real process's hot-tier writes are actually
        # readable by that SAME process across restarts (a fresh random
        # subdirectory per instance, the prior behavior, made the hot tier
        # write-only and leaked one directory per instance forever on shared
        # EFS). `hot_root` is overridable so a caller needing two isolated
        # coordinators sharing one durable `storage` backend within a SINGLE
        # process -- e.g. a test simulating two racing OS processes, which
        # would never share a local filesystem -- can inject distinct roots
        # explicitly instead of this class manufacturing isolation itself.
        self._intraday_coordinator = PeriodCacheCoordinator(
            storage=storage_backend,
            hot_root=(
                hot_root if hot_root is not None else get_rivus_runtime_dir() / "period-cache-hot"
            ),
        )
        # CLOB market terms (tick_size, neg_risk) are immutable for the life
        # of a condition_id — cached across discovery cycles (this instance is
        # long-lived across RollingContractCoordinator's periodic calls) so a
        # market already enriched on a prior cycle is never re-fetched.
        self._clob_terms_cache: Dict[str, tuple[Decimal, bool]] = {}

    def load(self) -> List[PredictionContractSpec]:
        """Return active specs (seed + 3-tier API fallback merged)."""
        now = datetime.now(timezone.utc)
        seed_is_absent = not self._seed_path.exists()

        # Seed as baseline — always consulted so research instruments are
        # available regardless of what the live API returns.
        seed_map: dict[str, PredictionContractSpec] = {
            s.instrument_id: s for s in self._load_from_seed() if s.expiry > now
        }

        if self._is_cache_fresh():
            cached = self._load_from_cache()
            if cached is not None:
                _overlay_unexpired(seed_map, cached, now)  # cache takes precedence
                return list(seed_map.values())

        api_specs = self._try_load_from_api()
        if api_specs is not None:
            if seed_is_absent:
                logger.info(
                    "optional_spec_seed_absent_using_live_discovery",
                    extra={"seed_path": str(self._seed_path)},
                )
            self._write_cache(api_specs)
            _overlay_unexpired(seed_map, api_specs, now)  # API takes precedence
            return list(seed_map.values())

        # API failed — try stale cache as fallback; else seed only
        _overlay_unexpired(seed_map, self._load_from_cache() or [], now)
        return list(seed_map.values())

    def load_catalog(self, include_closed: bool = True) -> List[PredictionContractSpec]:
        """Refresh the historical catalog from the API and return every spec ever seen.

        Unlike ``load()`` this includes expired/resolved markets, for point-in-time backtest
        universes. A temporary discovery instance uses ``include_closed``; ``self._config`` is not
        mutated.

        Tiered and single-flighted: a ``.mtime`` marker within ``config.cache_ttl_hours`` serves the
        shared catalog with zero HTTP; otherwise ``fetch_coalescer.coalesce_fetch`` admits ONE live
        sweep across workers (concurrent full sweeps get 429'd). Waiters raise
        ``FetchClaimUnavailableError`` if the sweep exceeds ``_FETCH_CLAIM_MAX_WAIT_SECONDS``. The
        marker is written only for a sweep that completed AND produced specs: a failed leg (closed
        markets included, ``require_closed=True``) or zero specs leaves no marker, so the next call
        refetches.
        """
        marker_key = self._catalog_refresh_marker_key(include_closed)

        def _sweep() -> List[PredictionContractSpec]:
            # Build a fresh discovery with include_closed=include_closed.
            # ``dataclasses.replace`` returns a NEW frozen config — original
            # ``self._config`` is left untouched.
            temp_config = dataclasses.replace(self._config, include_closed=include_closed)
            temp_discovery = PolymarketSpecDiscovery(
                client=self._client,
                storage_backend=self._storage,
                config=temp_config,
                seed_path=self._seed_path,
            )
            # best_effort=False: this method does a READ-AFTER-WRITE — it returns
            # ``HistoricalSpecCatalog(...).load_all()`` right after this fetch upserts
            # into that same catalog. Swallowing the write on a credential failure
            # here would silently return stale/empty data as if fresh, so the merge
            # must fail loud. All load_catalog callers are trusted (real credentials):
            # backtest catalog resolution in the trusted parent and the alpha-eval CLI.
            api_specs = temp_discovery._try_load_from_api(
                best_effort=False, require_closed=include_closed
            )
            if api_specs is None:
                raise RuntimeError(
                    "load_catalog: Polymarket API unreachable or client not connected. "
                    "Cannot refresh the historical spec catalog."
                )
            if not api_specs:
                logger.warning("load_catalog: API returned 0 matching specs; catalog may be stale")
            return api_specs

        def _mark_fresh(swept: List[PredictionContractSpec]) -> None:
            # A zero-spec sweep is the shape a degraded Gamma returns; marking
            # it fresh would pin that emptiness on every worker for the whole
            # TTL. Leave no marker so the next call retries instead.
            if swept:
                self._write_marker(marker_key)

        result = coalesce_fetch(
            pk=_CATALOG_REFRESH_CLAIM_PK,
            sk=marker_key,
            steps=CoalesceFetchSteps(
                still_needed=lambda: not self._is_marker_fresh(marker_key),
                fetch=_sweep,
                writeback=_mark_fresh,
                # No in-process view to invalidate: `_is_marker_fresh` reads the
                # durable backend on every call, so a peer's write is already
                # visible to the decisive re-check inside the claim.
                invalidate_local_view=lambda: None,
            ),
        )
        logger.info(
            "load_catalog_sweep",
            extra={
                "disposition": result.disposition.value,
                "include_closed": include_closed,
                "swept_spec_count": None if result.value is None else len(result.value),
                "marker_key": marker_key,
            },
        )

        return HistoricalSpecCatalog(storage_backend=self._storage).load_all()

    @staticmethod
    def _catalog_refresh_marker_key(include_closed: bool) -> str:
        return f"{CATALOG_REFRESH_MTIME_KEY_PREFIX}.include_closed_{include_closed}.mtime"

    def fetch_specs_for_conditions(self, condition_ids: frozenset[str]) -> ConditionSpecs:
        """Specs for exactly ``condition_ids`` (see ``_resolve_conditions``); captures fee
        schedules (best-effort durable warm-write on read-only storage)."""
        resolved, fee_schedules = self._resolve_conditions(condition_ids)
        n_captured = warm_durable_fee_schedules(self._storage, fee_schedules)
        logger.info(
            "polymarket_fee_schedules_captured",
            extra={"n_returned": len(fee_schedules), "n_appended": n_captured},
        )
        return resolved

    def capture_fee_schedules(self, condition_ids: frozenset[str]) -> list[VenueFeeSchedule]:
        """Fetch the fee schedule of every ``condition_ids`` from Gamma and append it to the store.

        Gamma returns only the schedule in force NOW, so a closed market's row records what it
        reads at ``captured_at``, not necessarily what applied during its life. A requested
        condition Gamma does not return, or whose schedule is malformed, raises
        ``FeeScheduleMissingError`` naming it and nothing is stored: no rate is ever guessed.
        Durable persistence degrades to a warning on read-only storage denial (e.g. least-privilege
        Batch blob policy) or CAS conflict exhaustion while returning the captured schedules so the
        caller can stage them into local scratch; any other storage error propagates loudly.
        """
        try:
            _, fee_schedules = self._resolve_conditions(condition_ids)
        except GammaNoUsableMarketsError as exc:
            raise FeeScheduleMissingError(
                f"Gamma returned no usable market for condition(s) {sorted(condition_ids)}: {exc}"
            ) from exc
        missing = sorted(
            {c.lower() for c in condition_ids} - {s.condition_id for s in fee_schedules}
        )
        if missing:
            raise FeeScheduleMissingError(
                f"Gamma returned no usable fee schedule for {len(missing)} condition(s): {missing}"
            )
        n_appended = warm_durable_fee_schedules(self._storage, fee_schedules)
        logger.info(
            "polymarket_fee_schedules_fetched_for_run",
            extra={"n_fetched": len(fee_schedules), "n_appended": n_appended},
        )
        return fee_schedules

    def condition_ids_for_event_instruments(self, instrument_ids: frozenset[str]) -> Dict[str, str]:
        """``{instrument_id: lowercased condition id}`` for the event ids Gamma knows.

        An event id is ``polymarket:event:<slug>[-<last 8 hex of the condition id>]``
        (``_generic_instrument_key``), so the market slug is the key with or without that
        suffix. Both candidates are asked per ``closed`` value (Gamma returns closed markets
        only under ``closed=true``) and a market counts only when ITS id, derived exactly as the
        catalog derives it, equals a requested one. An id Gamma does not return is absent.
        Writes nothing.
        """
        return {
            instrument_id: str(raw["conditionId"]).lower()
            for instrument_id, raw in self._event_rows(instrument_ids).items()
        }

    def event_is_closed(self, instrument_id: str) -> bool:
        """Whether Gamma has closed this event; its planned end date does not say so. Raises
        ``RuntimeError`` for an id Gamma does not return."""
        row = self._event_rows(frozenset({instrument_id})).get(instrument_id)
        if row is None:
            raise RuntimeError(f"no Polymarket market found for {instrument_id}")
        return row["closed"] is True

    def _event_rows(self, instrument_ids: frozenset[str]) -> Dict[str, Dict[str, object]]:
        if not self._client.is_connected:
            raise RuntimeError("Polymarket client is not connected; cannot resolve specs.")
        slugs: set[str] = set()
        for instrument_id in instrument_ids:
            key = instrument_id.removeprefix(EVENT_INSTRUMENT_PREFIX)
            slugs.add(key)
            with_suffix = _CONDITION_SUFFIX_KEY.fullmatch(key)
            if with_suffix is not None:
                slugs.add(with_suffix.group("slug"))
        ordered = sorted(slugs)
        found: Dict[str, Dict[str, object]] = {}
        for i in range(0, len(ordered), GAMMA_SLUG_BATCH_SIZE):
            batch = ordered[i : i + GAMMA_SLUG_BATCH_SIZE]
            for closed in ("false", "true"):
                resp = _get_gamma_with_retry(
                    self._client._session,
                    f"{GAMMA_API_URL}/markets",
                    params={"slug": batch, "closed": closed, "limit": len(batch)},
                    label="gamma_markets_by_slug",
                )
                resp.raise_for_status()
                for raw in resp.json():
                    condition_id = str(raw.get("conditionId") or "")
                    market_key = (
                        _generic_instrument_key(raw.get("slug"), condition_id)
                        if condition_id
                        else None
                    )
                    if (
                        market_key is not None
                        and f"{EVENT_INSTRUMENT_PREFIX}{market_key}" in instrument_ids
                    ):
                        found[f"{EVENT_INSTRUMENT_PREFIX}{market_key}"] = raw
        return found

    def market_spec(self, instrument_id: str) -> PredictionContractSpec:
        """The contract of one market, running or ended, found from its id alone.

        A rolling direction id names its coin, length and end, an event id its slug. Raises
        ``MarketNotLookedUpError`` for any other id and ``RuntimeError`` for a market Gamma does
        not return. Needs a config with ``include_closed``, or an ended direction market is
        filtered out.
        """
        rolling = _ROLLING_DIRECTION_ID.fullmatch(instrument_id)
        specs: Sequence[PredictionContractSpec] = ()
        if rolling is not None:
            minutes = int(rolling["minutes"])
            expiry = datetime.strptime(rolling["expiry"], "%Y%m%dT%H%MZ").replace(
                tzinfo=timezone.utc
            )
            specs = self._backfill_intraday_direction_specs_include_closed(
                underlying=rolling["underlying"],
                duration_minutes=minutes,
                start=expiry - timedelta(minutes=minutes),
                end=expiry,
            ).specs
        elif instrument_id.startswith(EVENT_INSTRUMENT_PREFIX):
            conditions = self.condition_ids_for_event_instruments(frozenset({instrument_id}))
            if conditions:
                specs = self.resolve_specs_without_capture(frozenset(conditions.values())).specs
        else:
            raise MarketNotLookedUpError(instrument_id)
        for spec in specs:
            if spec.instrument_id == instrument_id:
                return spec
        raise RuntimeError(f"no Polymarket market found for {instrument_id}")

    def resolve_specs_without_capture(self, condition_ids: frozenset[str]) -> ConditionSpecs:
        """Specs for exactly ``condition_ids`` like :meth:`fetch_specs_for_conditions`, writing
        nothing.

        For a caller that must not touch shared storage (a research run's private ingest):
        the fee schedules Gamma returns are discarded, not captured.
        """
        return self._resolve_conditions(condition_ids)[0]

    def _resolve_conditions(
        self, condition_ids: frozenset[str]
    ) -> tuple[ConditionSpecs, list[VenueFeeSchedule]]:
        """Specs for exactly ``condition_ids``, open AND closed. Writes nothing.

        Persist with :meth:`merge_new_specs`. Fee schedules are returned beside the specs. Markets
        go through ``_parse_spec`` (same instrument ids as the bar source); ``_filter_market``'s
        volume/active/expiry gates are deliberately not applied. Gamma returns only OPEN markets
        unless ``closed=true``, so each batch is queried once per ``closed`` value.

        A condition Gamma does not return, or ``_parse_spec`` rejects, is absent from the result. So
        is one with null/empty ``endDate`` in every response (``_parse_spec`` would stamp ``now``),
        listed in a ``polymarket_specs_for_conditions_excluded`` warning. A malformed NON-empty
        ``endDate`` raises ``PolymarketMalformedMessageError``.

        A market whose fee schedule does not parse, and BOTH of two conditions that parse to the
        same ``instrument_id``, land in ``skipped_conditions`` with a closed reason and a
        ``polymarket_specs_for_conditions_skipped`` warning (standing order 13). A condition
        returned twice in any letter case is one spec.

        Raises if not connected, a Gamma request fails, Gamma returns an unrequested condition (the
        filter was ignored), or every returned market was skipped.
        """
        if not self._client.is_connected:
            raise RuntimeError("Polymarket client is not connected; cannot resolve specs.")
        ids = sorted(condition_ids)
        tally = ConditionResolutionTally()
        captured_at = datetime.now(timezone.utc)
        for i in range(0, len(ids), GAMMA_CONDITION_IDS_BATCH_SIZE):
            batch = ids[i : i + GAMMA_CONDITION_IDS_BATCH_SIZE]
            for closed in ("false", "true"):
                resp = _get_gamma_with_retry(
                    self._client._session,
                    f"{GAMMA_API_URL}/markets",
                    params={"condition_ids": batch, "closed": closed, "limit": len(batch)},
                    label="gamma_markets_by_condition_ids",
                )
                resp.raise_for_status()
                rows = resp.json()
                requested = {c.lower() for c in batch}
                unexpected = sorted(
                    {str(r.get("conditionId", "")).lower() for r in rows} - requested
                )
                if unexpected:
                    raise ValueError(
                        f"Gamma /markets returned unrequested conditions {unexpected} for "
                        f"condition_ids batch {batch} (closed={closed}); refusing to parse them."
                    )
                for raw in rows:
                    self._absorb_market(raw, captured_at, tally)
        return (
            self._conditions_outcome(tally.specs, tally.no_end_date, tally.skipped, len(ids)),
            tally.fee_schedules,
        )

    def _absorb_market(
        self, raw: Dict[str, object], captured_at: datetime, tally: ConditionResolutionTally
    ) -> None:
        """Record one Gamma market's fee schedule and, when usable, its spec, in ``tally``."""
        # Every returned market's fee schedule is captured, mapped or not. A market
        # whose schedule does not parse (a bad value or a missing key) is skipped
        # alone, not allowed to fail every condition of the call (standing order 13).
        try:
            fee_schedule = parse_gamma_fee_schedule(raw, captured_at, GAMMA_API_HOST)
        except (ValueError, KeyError, TypeError, ArithmeticError):
            # ArithmeticError covers decimal.InvalidOperation (a non-numeric rate),
            # TypeError a feeSchedule that is not an object.
            tally.skipped[str(raw.get("conditionId", "")).lower()] = SKIP_FEE_SCHEDULE_MALFORMED
            return
        tally.fee_schedules.append(fee_schedule)
        spec = self._life_stamped_spec(raw, tally)
        if spec is None:
            return
        if spec.instrument_id in tally.conflicted:
            tally.skipped[spec.condition_id.lower()] = SKIP_INSTRUMENT_CONFLICT
            return
        try:
            _raise_on_spec_conflict(tally.specs.get(spec.instrument_id), spec)
        except ValueError:
            # Two conditions on one instrument: which one is right is unknowable, so
            # neither is kept (collapsing them would price the wrong market).
            held = tally.specs.pop(spec.instrument_id)
            tally.conflicted.add(spec.instrument_id)
            tally.skipped[held.condition_id.lower()] = SKIP_INSTRUMENT_CONFLICT
            tally.skipped[spec.condition_id.lower()] = SKIP_INSTRUMENT_CONFLICT
            return
        tally.specs[spec.instrument_id] = spec

    def _life_stamped_spec(
        self, raw: Dict[str, object], tally: ConditionResolutionTally
    ) -> Optional[PredictionContractSpec]:
        """The market's spec with its venue-close life applied, or ``None`` after recording why
        it is excluded (undated) or skipped in ``tally``."""
        # Raw Gamma boundary: an open long-dated market can carry endDate null.
        condition_key = str(raw["conditionId"]).lower()
        end_date_known = bool(raw.get("endDate"))
        resolution = parse_gamma_venue_resolution(raw) if raw.get("closed") else None
        if not end_date_known:
            if resolution is None:
                tally.no_end_date.add(condition_key)
                return None
            # The venue's own close stands in for the missing scheduled end.
            raw = {**raw, "endDate": resolution.resolved_at.isoformat()}
        spec = self._build_spec(raw)
        if spec is None:
            return None
        if not end_date_known and not is_venue_settled_event_contract(spec):
            tally.no_end_date.add(condition_key)
            return None
        if resolution is not None:
            try:
                spec = life_from_venue_close(
                    spec, resolution.resolved_at, end_date_known=end_date_known
                )
            except GenericEventLifeRefusedError as exc:
                tally.skipped[condition_key] = exc.reason.value
                return None
        if has_empty_contract_life(spec):
            _log_inconsistent_contract_life(spec)
            tally.skipped[spec.condition_id.lower()] = SKIP_INCONSISTENT_CONTRACT_LIFE
            return None
        return spec

    @staticmethod
    def _conditions_outcome(
        specs: Dict[str, PredictionContractSpec],
        no_end_date: set[str],
        skipped: Dict[str, str],
        n_requested: int,
    ) -> ConditionSpecs:
        """Log the excluded/skipped conditions and build the result; raise if none is usable."""
        # A condition dated under one ``closed`` query and null under the other is mapped.
        excluded = no_end_date - {s.condition_id.lower() for s in specs.values()}
        if excluded:
            logger.warning(
                "polymarket_specs_for_conditions_excluded",
                extra={
                    "reason": GAMMA_EXCLUDED_NO_END_DATE_REASON,
                    "n_conditions": len(excluded),
                    "condition_ids": sorted(excluded),
                },
            )
        # A condition skipped under one ``closed`` query but mapped under the other is mapped.
        mapped = {s.condition_id.lower() for s in specs.values()}
        skipped = {c: r for c, r in skipped.items() if c not in mapped}
        if skipped:
            reasons: Dict[str, int] = {}
            for reason in skipped.values():
                reasons[reason] = reasons.get(reason, 0) + 1
            logger.warning(
                "polymarket_specs_for_conditions_skipped",
                extra={
                    "n_conditions": len(skipped),
                    "reasons": reasons,
                    "condition_ids": [
                        safe_log_text(c) for c in sorted(skipped)[:_SKIPPED_CONDITIONS_LOG_CAP]
                    ],
                },
            )
            if not specs and not excluded:
                first = sorted(skipped)[0]
                raise GammaNoUsableMarketsError(
                    f"Gamma returned {len(skipped)} market(s) for {n_requested} requested "
                    f"condition(s), none usable (first: {safe_log_text(first)}: {skipped[first]})",
                    tuple(sorted(skipped.items())),
                )
        return ConditionSpecs(
            specs=tuple(specs.values()),
            undated_conditions=frozenset(excluded),
            skipped_conditions=tuple(
                (_printable_condition_id(c), r) for c, r in sorted(skipped.items())
            ),
        )

    def backfill_fee_schedules(
        self, condition_ids: frozenset[str], live_samples: Mapping[str, Decimal]
    ) -> int:
        """Fetch the fee schedule of ``condition_ids``, check it against live samples, then store
        it.

        ``live_samples`` maps a lowercased condition id to the taker rate observed
        on a live fill of that market; it must be non-empty and every sampled
        condition must be in ``condition_ids``. The fetched schedules are compared
        with the samples BEFORE anything is appended: a missing schedule raises
        ``FeeScheduleMissingError`` and a differing rate raises
        ``FeeScheduleSampleMismatchError``, and the store is left untouched.
        Returns the number of conditions Gamma answered.
        """
        if not live_samples:
            raise ValueError("backfill_fee_schedules needs at least one live sample to check")
        wanted = {c.lower() for c in condition_ids}
        outside = sorted(set(live_samples) - wanted)
        if outside:
            raise ValueError(f"live samples outside the backfilled conditions: {outside}")
        _, fee_schedules = self._resolve_conditions(condition_ids)
        fetched = {s.condition_id: s for s in fee_schedules}
        for condition_id, observed in sorted(live_samples.items()):
            if condition_id not in fetched:
                raise FeeScheduleMissingError(
                    f"Gamma returned no schedule for sample {condition_id}"
                )
            if fetched[condition_id].rate != observed:
                raise FeeScheduleSampleMismatchError(
                    f"{condition_id}: Gamma rate {fetched[condition_id].rate}, live sample "
                    f"{observed}"
                )
        VenueFeeScheduleStore(self._storage).append(fee_schedules)
        return len(wanted & set(fetched))

    def merge_new_specs(self, specs: List[PredictionContractSpec]) -> None:
        """Add ``specs`` whose ``instrument_id`` is not yet in the catalog; never overwrite.

        ``HistoricalSpecCatalog.merge`` is last-write-wins per ``instrument_id``
        with no field-level merge, and ``_parse_spec`` leaves ``tick_size`` /
        ``neg_risk`` unset, so overwriting would strip an enriched entry that
        ``venue_resolver`` requires. An existing entry for the same condition and
        tokens is kept as is (counted as skipped); one for a DIFFERENT condition or
        different token ids raises, since the bar source would price other trades.

        A new spec whose ``expiry`` is not after ``market_start`` makes ``insert_new`` refuse
        the WHOLE batch (loud); callers filter such markets upstream, so none should arrive.
        The insert is conditioned on the stored version and re-checks absence on conflict, so a
        concurrent writer's entry is never overwritten.
        """
        catalog = HistoricalSpecCatalog(storage_backend=self._storage)
        stored = catalog.load_ids([s.instrument_id for s in specs])
        existing = {s.instrument_id: s for s in stored}
        for spec in specs:
            _raise_on_spec_conflict(existing.get(spec.instrument_id), spec)
        new = [s for s in specs if s.instrument_id not in existing]
        if new:
            try:
                catalog.insert_new(new)
            except StorageWriteConflictError as exc:
                logger.warning(
                    "spec_catalog_durable_cache_write_skipped",
                    extra={
                        "reason": "cas_conflict",
                        "n_specs": len(new),
                        "error": stored_class_name(exc),
                    },
                )
                return
            except DURABLE_CACHE_WRITE_ERRORS as exc:
                if not is_readonly_storage_denial(exc):
                    raise
                logger.warning(
                    "spec_catalog_durable_cache_write_skipped",
                    extra={
                        "reason": "readonly_storage",
                        "n_specs": len(new),
                        "error": stored_class_name(exc),
                    },
                )
                return
        logger.info(
            "polymarket_specs_merged_new_only",
            extra={"n_added": len(new), "n_skipped_already_present": len(specs) - len(new)},
        )

    def _try_load_from_api(
        self, *, best_effort: bool = True, require_closed: bool = False
    ) -> Optional[List[PredictionContractSpec]]:
        """Fetch and parse markets from Gamma. Returns None on network failure.

        ``best_effort`` gates the durable catalog WRITE (see
        :func:`_merge_specs_best_effort`): the default ``True`` degrades a
        credential/connectivity failure to a warning (sandboxed engine child);
        ``load_catalog`` passes ``False`` so its read-after-write refresh fails
        loud instead of returning stale data on a swallowed write.

        ``require_closed`` gates the closed-market LEG: the default ``False``
        keeps ``load()``'s degrade-to-active-only behavior (a live caller
        wants the active specs it already has even if the closed page 429s),
        while ``load_catalog`` passes ``True`` because the closed history IS
        the thing it is fetching -- a swallowed closed leg there is a partial
        sweep, and a partial sweep recorded as a completed one pins the gap
        for the whole freshness TTL across every worker.
        """
        if not self._client.is_connected:
            logger.debug("Polymarket client is not connected — skipping API tier")
            return None
        session = self._client._session
        try:
            raw_markets = self._fetch_gamma_keyset(
                session=session,
                active=True,
                closed=False,
                max_markets=int(self._config.max_markets),
            )
        except (requests.RequestException, ValueError) as exc:
            logger.warning("Polymarket Gamma API failed: %s", exc)
            return None

        # Closed/expired markets — only when explicitly requested. Lets the
        # historical catalog backfill resolved contracts. A failure here is
        # NOT fatal: we already have the active specs, so log and continue
        # rather than discarding everything we just fetched.
        if self._config.include_closed:
            raw_markets.extend(self._fetch_closed_markets(session, require_closed))

        specs: List[PredictionContractSpec] = []
        for raw in raw_markets:
            spec = self._admit(raw)
            if spec is not None:
                specs.append(spec)
            if len(specs) >= self._config.max_markets:
                break

        # Persist every spec we ever see to the historical catalog. This is
        # cheap (parquet append) and survives across runs, so backtests can
        # reference contracts that have since expired.
        if specs:
            _merge_specs_best_effort(self._storage, specs, best_effort=best_effort)

        return specs

    def _fetch_closed_markets(
        self, session: Optional[requests.Session], require_closed: bool
    ) -> List[Dict[str, Any]]:
        """The closed-market Gamma leg; ``[]`` on failure unless ``require_closed``."""
        try:
            return self._fetch_gamma_keyset(
                session=session,
                active=False,
                closed=True,
                max_markets=int(self._config.max_markets),
            )
        except (requests.RequestException, ValueError) as exc:
            if require_closed:
                raise
            logger.warning(
                "Polymarket Gamma closed-market API failed: %s. Continuing with active only.",
                exc,
            )
            return []

    @staticmethod
    def _fetch_gamma_keyset(
        session: Optional[requests.Session],
        active: bool,
        closed: bool,
        max_markets: int,
    ) -> List[Dict[str, Any]]:
        """Fetch Gamma markets using cursor pagination.

        Gamma's offset endpoint rejects deep crawls.
        """
        active_session = _require_session(session)
        url = f"{GAMMA_API_URL}/markets/keyset"
        cursor: Optional[str] = None
        markets: List[Dict[str, Any]] = []
        while len(markets) < max_markets:
            params: Dict[str, Any] = {
                "active": "true" if active else "false",
                "closed": "true" if closed else "false",
                "limit": min(100, max_markets - len(markets)),
                "order": "volume",
                "ascending": "false",
            }
            if cursor is not None:
                params["after_cursor"] = cursor
            resp = _get_gamma_with_retry(
                active_session,
                url,
                params=params,
                label="gamma_markets_keyset",
            )
            resp.raise_for_status()
            data = resp.json()
            if isinstance(data, list):
                markets.extend(data)
                break
            page = data.get("markets")
            if page is None:
                page = data.get("data", [])
            markets.extend(list(page))
            cursor = data.get("next_cursor")
            if not cursor or not page:
                break
        return markets[:max_markets]

    def _fetch_slug_markets(
        self, prefix: str, duration_minutes: int, start_ts: int, end_ts: int
    ) -> List[Dict[str, Any]]:
        """Raw Gamma markets for each ``{prefix}-{N}m-{bucket_ts}`` slug in [start_ts, end_ts]."""
        duration_seconds = duration_minutes * 60
        raw_markets: List[Dict[str, Any]] = []
        seen_slugs: set[str] = set()
        session = self._client._session
        for ts in range(start_ts, end_ts + duration_seconds, duration_seconds):
            slug = f"{prefix}-{duration_minutes}m-{ts}"
            if slug in seen_slugs:
                continue
            seen_slugs.add(slug)
            resp = _get_gamma_with_retry(
                session,
                f"{GAMMA_API_URL}/markets",
                params={"slug": slug},
                label=f"gamma_markets_by_slug[{slug}]",
            )
            resp.raise_for_status()
            data = resp.json()
            page = data if isinstance(data, list) else data.get("data", [])
            raw_markets.extend(list(page))
        return raw_markets

    def _with_clob_terms(self, spec: PredictionContractSpec) -> PredictionContractSpec:
        if spec.condition_id not in self._clob_terms_cache:
            self._clob_terms_cache[spec.condition_id] = self._client.fetch_clob_market_terms(
                spec.condition_id
            )
        tick_size, neg_risk = self._clob_terms_cache[spec.condition_id]
        return dataclasses.replace(spec, tick_size=tick_size, neg_risk=neg_risk)

    def load_intraday_direction_specs(
        self,
        *,
        underlying: str,
        window: IntradayProbeWindow,
        best_effort: bool = True,
    ) -> List[PredictionContractSpec]:
        """Resolve short-duration direction contracts by exact Gamma slug.

        Gamma keyset ordering can omit low-volume rolling up/down contracts even while active. Their
        slugs are predictable (``btc-updown-15m-1782725400``, suffix = UTC bucket-start Unix
        seconds), so this targeted path complements the broad keyset crawl.

        ``best_effort`` gates the durable catalog write (:func:`_merge_specs_best_effort`). The
        default ``True`` suits callers that are not read-after-write (the credential-scrubbed engine
        child's rollover loop): they use the fetched specs whether or not the cache write lands.
        """
        if not self._client.is_connected:
            logger.debug("Polymarket client is not connected — skipping slug probe")
            return []
        prefix = _intraday_updown_slug_prefix(underlying)
        duration_minutes = window.duration_minutes
        if duration_minutes <= 0:
            raise ValueError(f"duration_minutes must be positive, got {duration_minutes}")

        ref = window.reference_time or datetime.now(timezone.utc)
        if ref.tzinfo is None:
            ref = ref.replace(tzinfo=timezone.utc)
        ref = ref.astimezone(timezone.utc)
        lookback = duration_minutes if window.lookback_minutes is None else window.lookback_minutes
        duration_seconds = duration_minutes * 60
        start_ts = int((ref - timedelta(minutes=lookback)).timestamp())
        end_ts = int((ref + timedelta(minutes=window.lookahead_minutes)).timestamp())
        start_ts -= start_ts % duration_seconds
        end_ts -= end_ts % duration_seconds

        raw_markets = self._fetch_slug_markets(prefix, duration_minutes, start_ts, end_ts)
        specs: List[PredictionContractSpec] = []
        for raw in raw_markets:
            spec = self._admit(raw)
            if spec is not None:
                specs.append(spec)

        specs = [self._with_clob_terms(spec) for spec in specs]

        if specs:
            _merge_specs_best_effort(self._storage, specs, best_effort=best_effort)
        return specs

    def backfill_intraday_direction_specs(
        self,
        *,
        span: IntradayBackfillRange,
        best_effort: bool = True,
        skipped: Optional[List[SkippedIntradayDate]] = None,
    ) -> List[PredictionContractSpec]:
        """Backfill historical intraday direction specs from exact event slugs.

        Needed because the volume-ordered, capped keyset crawl misses older short-lived rolling
        markets. Results are cached per UTC date (TTL 7 days for fixed windows), so overlapping
        windows fetch only new days.

        ``best_effort`` gates the durable write (:func:`_merge_specs_best_effort`); trusted callers
        that read the catalog back pass ``False``.

        ``skipped`` is an optional out-list of UTC dates the window gave up on: the window then has
        holes, which a caller building results from the specs should surface.
        """
        temp_config = dataclasses.replace(self._config, include_closed=True)
        temp_discovery = PolymarketSpecDiscovery(
            client=self._client,
            storage_backend=self._storage,
            config=temp_config,
            seed_path=self._seed_path,
        )
        return temp_discovery._backfill_intraday_specs_windowed(
            span, best_effort=best_effort, skipped=skipped
        )

    def _backfill_intraday_direction_specs_include_closed(
        self,
        *,
        underlying: str,
        duration_minutes: int,
        start: datetime,
        end: datetime,
        best_effort: bool = True,
    ) -> GammaDateFetchResult:
        if not self._client.is_connected:
            raise RuntimeError("backfill_intraday_direction_specs requires a connected client")
        prefix = _intraday_updown_slug_prefix(underlying)
        if duration_minutes <= 0:
            raise ValueError(f"duration_minutes must be positive, got {duration_minutes}")
        series_slug = _intraday_updown_series_slug(underlying, duration_minutes)
        if start.tzinfo is None or end.tzinfo is None:
            raise ValueError("start and end must be timezone-aware datetimes")
        start = start.astimezone(timezone.utc)
        end = end.astimezone(timezone.utc)
        if end <= start:
            raise ValueError(f"end must be after start, got start={start!r}, end={end!r}")

        duration_seconds = duration_minutes * 60
        start_ts = int(start.timestamp())
        end_ts = int(end.timestamp())
        start_ts -= start_ts % duration_seconds
        end_ts -= end_ts % duration_seconds

        session = self._client._session
        expiry_start = start + timedelta(seconds=duration_seconds)
        expiry_end = end + timedelta(seconds=duration_seconds)
        raw_markets, series_walk_termination = self._fetch_gamma_event_markets_by_series_slug(
            session,
            GammaSeriesWalk(
                series_slug=series_slug,
                start=expiry_start,
                end=expiry_end,
                boundary_pad=timedelta(seconds=duration_seconds),
            ),
        )

        specs = self._filter_and_parse_markets(raw_markets)

        # The exact-slug walk is the only authoritative enumeration of the window, so it runs
        # when the series walk found nothing usable (post-filter: raw markets can all fail
        # parsing) or ended on HTTP 422 mid-walk (a truncated list must not be cached as the
        # complete date).
        fallback_walk_ran = (
            not specs or series_walk_termination is GammaSeriesWalkTermination.HTTP_422
        )
        if fallback_walk_ran:
            fallback_raw_markets: List[Dict[str, Any]] = []
            for ts in range(start_ts, end_ts + duration_seconds, duration_seconds):
                for slug in (f"{prefix}-{duration_minutes}m-{ts}", f"{series_slug}-{ts}"):
                    fallback_raw_markets.extend(
                        self._fetch_gamma_event_markets_by_slug(session, slug)
                    )
            specs = self._filter_and_parse_markets(raw_markets + fallback_raw_markets)

        if specs:
            _merge_specs_best_effort(self._storage, specs, best_effort=best_effort)
        return GammaDateFetchResult(
            specs=specs,
            series_walk_termination=series_walk_termination,
            fallback_walk_ran=fallback_walk_ran,
        )

    def _filter_and_parse_markets(
        self, raw_markets: List[Dict[str, Any]]
    ) -> List[PredictionContractSpec]:
        """Filter + parse a raw Gamma market list into deduplicated specs."""
        specs: List[PredictionContractSpec] = []
        seen: set[str] = set()
        for raw in raw_markets:
            spec = self._admit(raw)
            if spec is None:
                continue
            if spec.instrument_id in seen:
                continue
            seen.add(spec.instrument_id)
            specs.append(spec)
        return specs

    @staticmethod
    def _fetch_gamma_event_markets_by_slug(
        session: Optional[requests.Session],
        slug: str,
    ) -> List[Dict[str, Any]]:
        """Fetch nested markets from one Gamma event slug."""
        resp = _get_gamma_with_retry(
            _require_session(session),
            f"{GAMMA_API_URL}/events",
            params={"slug": slug},
            label=f"gamma_events_by_slug[{slug}]",
        )
        resp.raise_for_status()
        data = resp.json()
        events = data if isinstance(data, list) else data.get("data", [])
        raw_markets: List[Dict[str, Any]] = []
        for event in events:
            raw_markets.extend(_flatten_event_markets(event, slug))
        return raw_markets

    @staticmethod
    def _fetch_gamma_event_markets_by_series_slug(
        session: Optional[requests.Session],
        walk: GammaSeriesWalk,
        *,
        page_size: int = GAMMA_EVENTS_MAX_PAGE_SIZE,
    ) -> Tuple[List[Dict[str, Any]], GammaSeriesWalkTermination]:
        """Fetch nested markets from a paginated Gamma event series slug.

        Returns the raw markets and how the walk ended. A 422 is ``HTTP_422``, distinct from
        ``EXHAUSTED_CLEAN``: mid-walk it is no evidence the series is exhausted.

        ``[start, end]`` is pushed to the server as ``end_date_min``/``end_date_max`` widened by
        ``boundary_pad`` (one expiry bucket) on each side, because Gamma's inclusive/exclusive
        bounds are unspecified and a contract the server never sends cannot be recovered (silent
        under-fetch). The client-side window guard stays authoritative. Do not remove the pad.

        Advance by the number of events returned, never by the requested ``page_size``.
        """
        series_slug, start, end, boundary_pad = (
            walk.series_slug,
            walk.start,
            walk.end,
            walk.boundary_pad,
        )
        raw_markets: List[Dict[str, Any]] = []
        termination = GammaSeriesWalkTermination.EXHAUSTED_CLEAN
        active_session = _require_session(session)
        offset = 0
        while True:
            resp = _get_gamma_with_retry(
                active_session,
                f"{GAMMA_API_URL}/events",
                params={
                    "series_slug": series_slug,
                    "limit": page_size,
                    "offset": offset,
                    "end_date_min": _format_gamma_timestamp(start - boundary_pad),
                    "end_date_max": _format_gamma_timestamp(end + boundary_pad),
                },
                label=f"gamma_events_by_series[{series_slug}]",
            )
            if resp.status_code == 422:
                termination = GammaSeriesWalkTermination.HTTP_422
                break
            resp.raise_for_status()
            data = resp.json()
            events = data if isinstance(data, list) else data.get("data", [])
            if not events:
                termination = GammaSeriesWalkTermination.EXHAUSTED_CLEAN
                break
            for event in events:
                if not event.get("endDate"):
                    continue  # an event with no end date lies in no date window
                event_end = _parse_polymarket_timestamp(event["endDate"])
                if event_end.tzinfo is None:
                    event_end = event_end.replace(tzinfo=timezone.utc)
                if event_end < start or event_end > end:
                    continue
                raw_markets.extend(_flatten_event_markets(event, series_slug))
            offset += len(events)
        return raw_markets, termination

    def _filter_market(self, raw: Dict[str, Any]) -> bool:
        """Return True if the market passes coarse pre-parse filters."""
        # Inactive markets are always rejected unless include_closed is set
        # (closed markets are inactive by definition on Gamma).
        if not raw.get("active", True) and not self._config.include_closed:
            return False
        if raw.get("closed", False) and not self._config.include_closed:
            return False
        question = str(raw.get("question") or raw.get("title") or "")
        slug = str(raw.get("slug") or "")
        is_intraday_direction = (
            _DIRECTION_PATTERN.search(question) is not None
            and (_DURATION_PATTERN.search(question) or _DURATION_PATTERN.search(slug)) is not None
        )
        if not is_intraday_direction:
            volume = _parse_optional_decimal(raw.get("volume", "0"))
            if volume is None or volume < self._config.min_volume_usd:
                return False
        # Token IDs must contain 2 entries (YES + NO).
        token_ids_raw = raw.get("clobTokenIds")
        token_ids = self._parse_token_ids(token_ids_raw)
        if len(token_ids) < 2:
            logger.warning(
                "Skipping market %s — clobTokenIds has %d entries",
                raw.get("conditionId", "?"),
                len(token_ids),
            )
            return False
        # End date must be in the future — unless include_closed allows past
        # expiries through for catalog backfill.
        # A market without an end date (open long-dated) has no contract life to trade.
        if not raw.get("endDate"):
            return False
        end_date = _parse_polymarket_timestamp(raw["endDate"])
        if end_date <= datetime.now(timezone.utc) and not self._config.include_closed:
            return False
        return True

    def _admit(self, raw: Dict[str, Any]) -> Optional[PredictionContractSpec]:
        """The spec of a Gamma market that passes ``_filter_market``, else None.

        A malformed market (a field that does not parse) is skipped alone with a named warning:
        one bad venue row must not abort the discovery of every other market.
        """
        try:
            if not self._filter_market(raw):
                return None
            return self._parse_spec(raw)
        except PolymarketMalformedMessageError as exc:
            logger.warning(
                "polymarket_market_malformed_skipped",
                extra={"condition_id": raw.get("conditionId"), "field": exc.field},
            )
            return None

    def _parse_spec(self, raw: Dict[str, Any]) -> Optional[PredictionContractSpec]:
        """Parse a raw Gamma market dict → spec, or None if it does not map or its life is empty.

        A market whose ``expiry`` is not after its ``market_start`` (Gamma serves a recurring
        market's stale template ``endDate`` against a fresh ``startDate``) is dropped with a
        warning naming it: it has no tradeable life, so it never reaches the catalog.
        """
        spec = self._build_spec(raw)
        if spec is not None and has_empty_contract_life(spec):
            _log_inconsistent_contract_life(spec)
            return None
        return spec

    def _build_spec(self, raw: Dict[str, Any]) -> Optional[PredictionContractSpec]:
        """Parse a raw Gamma market dict → spec, or None if title doesn't match."""
        question = raw.get("question") or raw.get("title") or ""
        if not question:
            return None

        end_date, market_start = _gamma_spec_window(raw)

        token_ids = self._parse_token_ids(raw.get("clobTokenIds"))
        if len(token_ids) < 2:
            return None
        tokens = GammaMarketTokens(
            condition_id=raw.get("conditionId") or raw.get("condition_id") or "",
            yes_token=token_ids[0],
            no_token=token_ids[1],
        )
        typed = _typed_crypto_spec(
            _GammaSpecInput(
                raw=raw,
                question=question,
                slug=str(raw.get("slug") or ""),
                tokens=tokens,
                end_date=end_date,
                market_start=market_start,
            )
        )
        if typed is not None:
            return typed
        return self._parse_generic_event_spec(
            raw=raw,
            question=question,
            tokens=tokens,
            end_date=end_date,
            market_start=market_start,
        )

    def _parse_generic_event_spec(
        self,
        *,
        raw: Dict[str, Any],
        question: str,
        tokens: GammaMarketTokens,
        end_date: datetime,
        market_start: datetime,
    ) -> Optional[PredictionContractSpec]:
        """Parse any tokenized Gamma market into a generic event spec."""
        if not tokens.condition_id:
            return None
        slug = raw.get("slug")
        slug_str = str(slug) if slug else None
        instrument_key = _generic_instrument_key(slug_str, tokens.condition_id)
        if instrument_key is None:
            return None
        return PredictionContractSpec(
            instrument_id=f"polymarket:event:{instrument_key}",
            venue="polymarket",
            condition_id=tokens.condition_id,
            yes_token_id=tokens.yes_token,
            no_token_id=tokens.no_token,
            underlying="POLYMARKET_EVENT",
            strike_usd=None,
            expiry=end_date,
            contract_subtype=PredictionContractSubtype.GENERIC_EVENT,
            market_start=market_start,
            question=question,
            slug=slug_str,
            event_url=f"{POLYMARKET_EVENT_URL}/{slug_str}" if slug_str else None,
            outcome_labels=_parse_outcome_labels(raw),
            category=_parse_category(raw),
            tags=_parse_tags(raw),
            liquidity_usd=_parse_optional_decimal(raw.get("liquidity")),
            volume_usd=_parse_optional_decimal(raw.get("volume")),
        )

    def _is_marker_fresh(self, mtime_key: str) -> bool:
        """Whether the durable ``.mtime`` marker at ``mtime_key`` is within TTL.

        A missing or unparseable marker is stale, never fresh -- the only way
        to read as fresh is a marker a successful write actually left behind.
        """
        if not self._storage.exists(mtime_key):
            return False
        raw = self._storage.read_bytes(mtime_key)
        if not raw.isascii():
            return False
        text = raw.decode("ascii").strip()
        if _MARKER_FLOAT_RE.fullmatch(text) is None:
            return False
        mtime = float(text)
        age_seconds = time.time() - mtime
        return age_seconds <= self._config.cache_ttl_hours * 3600

    def _write_marker(self, mtime_key: str) -> None:
        self._storage.write_bytes(mtime_key, str(time.time()).encode("utf-8"))

    def _is_cache_fresh(self) -> bool:
        """Whether the cache exists and its mtime is within TTL."""
        if not self._storage.exists(CACHE_KEY):
            return False
        return self._is_marker_fresh(CACHE_MTIME_KEY)

    def _load_from_cache(self) -> Optional[List[PredictionContractSpec]]:
        """Load specs from the Parquet cache, or None if cache missing/corrupt."""
        if not self._storage.exists(CACHE_KEY):
            return None
        try:
            raw = self._storage.read_bytes(CACHE_KEY)
            df = pd.read_parquet(io.BytesIO(raw), engine="pyarrow")
        except (OSError, ValueError) as exc:
            logger.warning("Spec cache read failed: %s", exc)
            return None
        # ``to_dict(orient="records")`` is vectorised and avoids the per-row
        # ``pd.Series`` construction cost of ``iterrows()``.
        return [self._row_to_spec(row) for row in df.to_dict(orient="records")]

    def _write_cache(self, specs: List[PredictionContractSpec]) -> None:
        """Atomically persist specs to the Parquet cache."""
        records = [self._spec_to_row(s) for s in specs]
        df = pd.DataFrame(records)
        buf = io.BytesIO()
        df.to_parquet(buf, engine="pyarrow", index=False)
        try:
            self._storage.write_bytes(CACHE_KEY, buf.getvalue())
            # Persist mtime alongside the cache (storage backends may strip mtime).
            self._write_marker(CACHE_MTIME_KEY)
        except DURABLE_CACHE_WRITE_ERRORS as exc:
            if not is_readonly_storage_denial(exc):
                raise
            logger.warning(
                "spec_snapshot_cache_write_skipped",
                extra={"n_specs": len(specs), "error": stored_class_name(exc)},
            )

    #
    # Migrated onto `PeriodCacheCoordinator`/`CacheWritePlan` for BOTH
    # cross-process coalescing and storage (the bespoke Parquet+`.mtime`
    # cache this tier used before is retired). Disposition
    # (CONFIRMED_EMPTY/UNCONFIRMED_EMPTY) semantics stay in
    # `PolymarketIntradayBackfillSource`, this class's own adapter
    # -- the generic coordinator knows nothing about them.

    def _intraday_backfill_source(
        self, underlying: str, duration_minutes: int, *, best_effort: bool
    ) -> PolymarketIntradayBackfillSource:
        def _fetch_two_dates(date_start: datetime, date_end: datetime) -> GammaDateFetchResult:
            return self._backfill_intraday_direction_specs_include_closed(
                underlying=underlying,
                duration_minutes=duration_minutes,
                start=date_start,
                end=date_end,
                best_effort=best_effort,
            )

        return PolymarketIntradayBackfillSource(
            storage=self._storage,
            underlying=underlying,
            duration_minutes=duration_minutes,
            fetch_two_dates=_fetch_two_dates,
        )

    def _intraday_backfill_disposition_key(
        self, underlying: str, duration_minutes: int, date_utc: datetime
    ) -> str:
        source = self._intraday_backfill_source(underlying, duration_minutes, best_effort=True)
        return source.disposition_key(date_to_period(date_utc))

    def _read_intraday_backfill_disposition(
        self, underlying: str, duration_minutes: int, date_utc: datetime
    ) -> Optional[IntradayBackfillDisposition]:
        source = self._intraday_backfill_source(underlying, duration_minutes, best_effort=True)
        return source.read_disposition(date_to_period(date_utc))

    def _load_intraday_backfill_cache(
        self, underlying: str, duration_minutes: int, date_utc: datetime
    ) -> Optional[List[PredictionContractSpec]]:
        """Read-only durable-state check for a specific UTC date: the
        coordinator's tiered `peek` (hot -> cold), gated by
        `PolymarketIntradayBackfillSource.is_period_satisfied` -- returns
        ``None`` on a genuine miss (including an untrustworthy
        UNCONFIRMED_EMPTY payload), never fetches.
        """
        source = self._intraday_backfill_source(underlying, duration_minutes, best_effort=True)
        period = date_to_period(date_utc)
        table = self._intraday_coordinator.peek(source, source.symbol, period)
        if table is None:
            return None
        return table_to_specs(table)

    def invalidate_intraday_backfill_cache(
        self, underlying: str, duration_minutes: int, date_utc: datetime
    ) -> None:
        """Force the next touch of this date to re-fetch, by deleting its
        payload artifact (hot + cold + commit marker). The disposition
        sidecar (if any) is left untouched -- a CONFIRMED_EMPTY disposition
        does not gate ``fetch_period``, and a subsequent non-empty fetch
        deletes it. There is no TTL: a NONEMPTY or CONFIRMED_EMPTY payload is
        a permanent durable hit, so eviction is always explicit.
        """
        source = self._intraday_backfill_source(underlying, duration_minutes, best_effort=True)
        period = date_to_period(date_utc)
        self._intraday_coordinator.invalidate(source, source.symbol, period)

    def invalidate_intraday_backfill_range(
        self, span: IntradayBackfillRange, *, below_spec_count: Optional[int]
    ) -> int:
        """Invalidate each UTC date of ``span`` (all, or only those caching fewer than
        ``below_spec_count`` specs) so the next backfill re-discovers it. Returns the count."""
        day = span.start.astimezone(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
        last = span.end.astimezone(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
        invalidated = 0
        while day <= last:
            cached = self._load_intraday_backfill_cache(span.underlying, span.duration_minutes, day)
            if cached is not None and (below_spec_count is None or len(cached) < below_spec_count):
                self.invalidate_intraday_backfill_cache(span.underlying, span.duration_minutes, day)
                invalidated += 1
            day += timedelta(days=1)
        return invalidated

    def _backfill_intraday_specs_windowed(
        self,
        span: IntradayBackfillRange,
        *,
        best_effort: bool = True,
        skipped: Optional[List[SkippedIntradayDate]] = None,
    ) -> List[PredictionContractSpec]:
        """Backfill intraday direction specs over a date range, using per-date caching.

        Decomposes the date range into individual UTC dates and checks the cache for
        each date. Fetches only missing dates from the API, then caches results per date
        so future backtests with overlapping windows reuse cached entries.

        Args:
            span: the series (``underlying`` BTC or ETH, ``duration_minutes`` bucket
                size 15, 60, etc.) and the window: ``start`` / ``end`` are inclusive and
                normalized to UTC midnight
            best_effort: Whether to swallow durable-store write errors (see
            _merge_specs_best_effort)
            skipped: Optional out-list; each UTC date given up on after the attempt cap
                (``IntradayBackfillUnconfirmedAfterMaxAttemptsError``, sticky until its
                disposition key is deleted) is appended with its reason. Such a date is
                skipped with a warning and counted in the summary, and the window fails
                only when no date produced a spec. Any other error still aborts.
        """
        underlying, duration_minutes = span.underlying, span.duration_minutes
        start, end = span.start, span.end
        if not self._client.is_connected:
            logger.debug("Polymarket client not connected — skipping windowed backfill")
            return []

        # Normalize to UTC midnights
        start_utc = start.astimezone(timezone.utc).replace(
            hour=0, minute=0, second=0, microsecond=0
        )
        end_utc = end.astimezone(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)

        if end_utc < start_utc:
            raise ValueError(f"end ({end_utc}) must be >= start ({start_utc})")

        # Collect cached and missing dates
        all_specs: dict[str, PredictionContractSpec] = {}  # by instrument_id
        missing_dates: list[datetime] = []

        current_date = start_utc
        while current_date <= end_utc:
            cached = self._load_intraday_backfill_cache(underlying, duration_minutes, current_date)
            if cached is not None:
                for spec in cached:
                    all_specs[spec.instrument_id] = spec
            else:
                missing_dates.append(current_date)
            current_date += timedelta(days=1)

        if missing_dates:
            self._backfill_missing_intraday_dates(
                span, missing_dates, all_specs, best_effort, skipped
            )

        return list(all_specs.values())

    def _backfill_missing_intraday_dates(
        self,
        span: IntradayBackfillRange,
        missing_dates: list[datetime],
        all_specs: dict[str, PredictionContractSpec],
        best_effort: bool,
        skipped: Optional[List[SkippedIntradayDate]],
    ) -> None:
        """Fetch each missing UTC date through the period cache and merge into ``all_specs``."""
        underlying, duration_minutes = span.underlying, span.duration_minutes
        logger.info(
            "intraday_backfill_cache_miss",
            extra={
                "underlying": underlying,
                "duration_minutes": duration_minutes,
                "missing_date_count": len(missing_dates),
            },
        )
        backfilled_dates = 0
        skipped_here: list[SkippedIntradayDate] = []
        first_skip: IntradayBackfillUnconfirmedAfterMaxAttemptsError | None = None
        source = self._intraday_backfill_source(
            underlying, duration_minutes, best_effort=best_effort
        )
        for date in missing_dates:
            period = date_to_period(date)

            try:
                # Gated through `PeriodCacheCoordinator`/`coalesce_fetch`
                # rather than an unconditional live call:
                # without it, every concurrent session backfilling the
                # same (underlying, duration_minutes, date) independently
                # hits gamma-api.polymarket.com for the identical window,
                # multiplying calls Nx and exhausting quota into 429s —
                # The same coordinator call also applies the
                # disposition-before-payload / delete-before-write crash-safety ordering via
                # `CacheWritePlan` (`source.companion_plan`).
                #
                # `PeriodFetchOutcome.fetched_here` tells us directly whether
                # THIS call performed the live fetch (and ran its writeback,
                # with the disposition sidecar `companion_plan` attaches).
                outcome = self._intraday_coordinator.read_or_fetch_with_companions(
                    source,
                    source.symbol,
                    period,
                    companion_plan=partial(source.companion_plan, period),
                )
            except IntradayBackfillUnconfirmedAfterMaxAttemptsError as exc:
                # Standing order 13: this date's disposition is sticky (every later job
                # covering it raises until the key is deleted). Skip it loudly instead of
                # failing every window that contains it; no usable date at all still fails.
                first_skip = first_skip or exc
                skip = SkippedIntradayDate(
                    date=date.strftime("%Y-%m-%d"),
                    reason=INTRADAY_DATE_SKIP_UNCONFIRMED_EMPTY,
                )
                skipped_here.append(skip)
                logger.warning(
                    "intraday_backfill_date_skipped",
                    extra={
                        "underlying": underlying,
                        "duration_minutes": duration_minutes,
                        "date": skip.date,
                        "reason": skip.reason,
                        "error": str(exc),
                    },
                )
                continue
            except Exception as exc:  # indeterministic Gamma API; log the outcome, then fail loud
                logger.warning(
                    "intraday_backfill_failure",
                    extra={
                        "underlying": underlying,
                        "duration_minutes": duration_minutes,
                        "date": date.strftime("%Y-%m-%d"),
                        "error": str(exc),
                    },
                )
                raise

            specs = table_to_specs(outcome.table)
            for spec in specs:
                all_specs[spec.instrument_id] = spec

            if outcome.fetched_here:
                if specs:
                    backfill_outcome = IntradayBackfillOutcome.NONEMPTY
                else:
                    disposition = source.read_disposition(period)
                    assert disposition is not None, (
                        "a persisted fetch must always leave a disposition sidecar"
                    )
                    backfill_outcome = disposition.outcome
                logger.info(
                    "intraday_backfill_success",
                    extra={
                        "underlying": underlying,
                        "duration_minutes": duration_minutes,
                        "date": date.strftime("%Y-%m-%d"),
                        "spec_count": len(specs),
                        "outcome": backfill_outcome.value,
                    },
                )
            else:
                # A peer coalesced this date's live fetch while we
                # waited; `outcome.table` is already re-derived from
                # durable state exactly as a fresh top-of-loop cache hit
                # would be.
                logger.info(
                    "intraday_backfill_coalesced",
                    extra={
                        "underlying": underlying,
                        "duration_minutes": duration_minutes,
                        "date": date.strftime("%Y-%m-%d"),
                        "spec_count": len(specs),
                    },
                )
            backfilled_dates += 1

        logger.info(
            "intraday_backfill_summary",
            extra={
                "underlying": underlying,
                "duration_minutes": duration_minutes,
                "requested_dates": len(missing_dates),
                "backfilled_dates": backfilled_dates,
                "skipped_dates": len(skipped_here),
                "total_specs": len(all_specs),
            },
        )
        if skipped is not None:
            skipped.extend(skipped_here)
        if first_skip is not None and not all_specs:
            raise IntradayBackfillUnconfirmedAfterMaxAttemptsError(
                f"{underlying} {duration_minutes}m: no usable spec in the window; "
                f"{len(skipped_here)} date(s) skipped ({skipped_here[0].date}.."
                f"{skipped_here[-1].date}) and nothing was cached; first: {first_skip}"
            ) from first_skip

    def _load_from_seed(self) -> List[PredictionContractSpec]:
        """Load specs from the bundled seed JSON file."""
        if not self._seed_path.exists():
            return []
        try:
            entries = json.loads(self._seed_path.read_text())
        except (OSError, ValueError) as exc:
            logger.warning("Seed JSON unreadable: %s", exc)
            return []
        out: List[PredictionContractSpec] = []
        for entry in entries:
            spec = self._parse_seed_entry(entry)
            if spec is not None:
                out.append(spec)
        return out

    @staticmethod
    def _parse_seed_entry(entry: Dict[str, Any]) -> Optional[PredictionContractSpec]:
        """Convert one seed JSON record to a spec, or None on malformed input."""
        try:
            underlying = entry["underlying"]
            strike_raw = entry.get("strike_usd")
            strike: Optional[Decimal] = Decimal(str(strike_raw)) if strike_raw is not None else None
            expiry = _parse_polymarket_timestamp(entry["expiry"])
            if expiry.tzinfo is None:
                expiry = expiry.replace(tzinfo=timezone.utc)
            instrument_id = entry.get("instrument_id") or (
                f"polymarket:{underlying}-"
                f"{_format_strike_for_id(strike) if strike is not None else 'ATH'}-"
                f"{expiry.strftime('%Y%m%d')}"
            )
            duration_raw = entry.get("duration_minutes")
            duration_minutes: Optional[int] = (
                int(duration_raw) if duration_raw is not None else None
            )
            contract_subtype = entry.get("contract_subtype", "threshold_above")
            spec_kwargs: Dict[str, Any] = {}
            if (
                contract_subtype == PredictionContractSubtype.DIRECTION
                and duration_minutes is not None
                and duration_minutes > 0
            ):
                # Same normalization as _parse_spec and row_to_spec: a direction contract's
                # market_start IS its question-window start. Seed entries carry no startDate, so
                # without this the spec would silently default to the epoch.
                spec_kwargs["market_start"] = direction_window_start(expiry, duration_minutes)
            return PredictionContractSpec(
                instrument_id=instrument_id,
                venue=entry.get("venue", "polymarket"),
                condition_id=entry["condition_id"],
                yes_token_id=entry["yes_token_id"],
                no_token_id=entry["no_token_id"],
                underlying=underlying,
                strike_usd=strike,
                expiry=expiry,
                contract_subtype=contract_subtype,
                duration_minutes=duration_minutes,
                **spec_kwargs,
            )
        except (KeyError, InvalidOperation, ValueError, TypeError) as exc:
            logger.warning("Bad seed entry %s: %s", entry, exc)
            return None

    @staticmethod
    def _parse_token_ids(raw: str | list | None) -> List[str]:
        """Polymarket returns ``clobTokenIds`` as a JSON-encoded string."""
        if raw is None:
            return []
        if isinstance(raw, list):
            return [str(x) for x in raw]
        if isinstance(raw, str):
            try:
                parsed = json.loads(raw)
            except ValueError:
                return []
            if isinstance(parsed, list):
                return [str(x) for x in parsed]
        return []

    _spec_to_row = staticmethod(spec_to_row)
    _row_to_spec = staticmethod(row_to_spec)


def _generic_instrument_key(slug: Optional[str], condition_id: str) -> Optional[str]:
    source = slug or condition_id
    key = re.sub(r"[^A-Za-z0-9._-]+", "-", source).strip("-").lower()
    if not key:
        return None
    suffix = condition_id[-8:].lower()
    if suffix and suffix not in key:
        return f"{key}-{suffix}"
    return key


def _parse_outcome_labels(raw: Mapping[str, object]) -> tuple[str, ...]:
    outcomes_raw = raw.get("outcomes")
    if isinstance(outcomes_raw, str):
        try:
            parsed = json.loads(outcomes_raw)
        except ValueError:
            parsed = []
    else:
        parsed = outcomes_raw
    if isinstance(parsed, list) and parsed:
        return tuple(str(label) for label in parsed)

    tokens = raw.get("tokens")
    if isinstance(tokens, list):
        labels = [
            str(token["outcome"])
            for token in tokens
            if isinstance(token, dict) and token.get("outcome")
        ]
        if labels:
            return tuple(labels)
    return ()


def _parse_category(raw: Mapping[str, object]) -> Optional[str]:
    category = raw.get("category")
    if isinstance(category, dict):
        for key in ("label", "name", "slug"):
            value = category.get(key)
            if value:
                return str(value)
        return None
    if category:
        return str(category)
    return None


def _parse_tags(raw: Mapping[str, object]) -> tuple[str, ...]:
    tags_raw = raw.get("tags")
    if not isinstance(tags_raw, list):
        return ()
    tags: list[str] = []
    for tag in tags_raw:
        if isinstance(tag, dict):
            for key in ("label", "name", "slug"):
                value = tag.get(key)
                if value:
                    tags.append(str(value))
                    break
        elif tag:
            tags.append(str(tag))
    return tuple(tags)


_MARKER_FLOAT_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")
_OPTIONAL_DECIMAL_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE]([+-]?\d+))?$")
_MAX_DECIMAL_EXP_DIGITS = 15


def _parse_optional_decimal(raw: object) -> Optional[Decimal]:
    if raw is None or raw == "" or isinstance(raw, bool):
        return None
    if isinstance(raw, Decimal):
        return raw
    text = str(raw).strip()
    match = _OPTIONAL_DECIMAL_RE.fullmatch(text)
    if match is None:
        return None
    exp = match.group(1)
    if exp is not None and len(exp.lstrip("+-0")) > _MAX_DECIMAL_EXP_DIGITS:
        return None
    return Decimal(text)


def _format_strike_for_id(strike: Decimal) -> str:
    """Format a Decimal strike for an instrument-id segment."""
    if strike >= Decimal("1000000") and strike % Decimal("1000000") == 0:
        return f"{int(strike / Decimal('1000000'))}M"
    if strike >= Decimal("1000") and strike % Decimal("1000") == 0:
        return f"{int(strike / Decimal('1000'))}K"
    return f"{int(strike)}"
