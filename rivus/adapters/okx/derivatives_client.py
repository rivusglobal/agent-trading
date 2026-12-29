"""OKX public derivatives client: perp open interest (USD) and liquidation notional.

- Open interest: ``GET /api/v5/rubik/stat/contracts/open-interest-history`` with
  ``period=1H&limit=100`` (``/public/open-interest`` has no history). Rows are
  ``[ts, oi, oiCcy, oiUsd]``; ``oiUsd`` (``row[3]``) is used. ``ts`` is the period's OPEN and
  the value is the snapshot at its end. The ``after`` cursor is ignored; ``end=<ms>`` (exclusive)
  pages back. ``period=1Dutc`` (UTC days) goes back to early 2024.
- Liquidations: ``GET /api/v5/public/liquidation-orders?instType=SWAP&state=filled`` per
  ``uly``, one object with a ``details`` list. ``after=<oldest ts>`` pages back about 24
  hours only (``_LIQUIDATION_COVERAGE_DEPTH_HOURS``, measured).

``ts``/``bar_open`` is the bar-OPEN instant as OKX reports it; the availability stamp
(bar open + 1h) is computed by the JOB, not here. Only CLOSED hours are returned: the forming
hour's value still moves and a later hour has none, and a stored row is never rewritten.
The vendor HTTP call (``session.get``) is the only try/except site.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Callable, NotRequired, Protocol, TypedDict, runtime_checkable

import requests

from rivus.adapters.local.rate_limit_retry_get import (
    JsonGetRequest,
    RateLimitRetryEndpoint,
    RateLimitRetryTransport,
    exponential_rate_limit_policy,
    get_retrying_rate_limit,
)
from rivus.adapters.okx.catalog_seed import okx_catalog_symbol
from rivus.adapters.okx.constant import (
    OKX_CODE_RATE_LIMIT,
    OKX_CODE_SUCCESS,
    OKX_INSTRUMENT_UNAVAILABLE_CODES,
    OKX_TRANSIENT_BODY_ERROR_CODES,
)
from rivus.core.market_data.fetch.errors import TransientVenueError, VenueRateLimitError
from rivus.core.market_data.fields.ingestion.vendor_decimal import (
    parse_vendor_decimal,
    require_float_range,
)

logger = logging.getLogger(__name__)

OKX_OI_HISTORY_URL = "https://www.okx.com/api/v5/rubik/stat/contracts/open-interest-history"
OKX_LIQUIDATIONS_URL = "https://www.okx.com/api/v5/public/liquidation-orders"

# The explicit supported coin set (ARCH_GUIDANCE 5) -- deliberately NOT
# bybit_microstructure_job's regex-based generic okx_perp_to_bybit_symbol mapper,
# which maps TO Bybit and is a broader, different inference. Every coin of the
# catalog's OKX perp seeds (okx_seed.csv + okx_broad_crypto_seed.csv), each probed
# against the live public rubik open-interest-history and liquidation-orders
# endpoints. A coin added to a seed that is not
# probed and added here is skipped by the job, never guessed.
OKX_PERP_COINS: tuple[str, ...] = (
    "BTC",
    "ETH",
    "DOGE",
    "AVAX",
    "UNI",
    "XRP",
    "ADA",
    "LINK",
    "DOT",
    "ATOM",
    "LTC",
    "BCH",
    "ETC",
    "AAVE",
    "COMP",
    "SOL",
    "SHIB",
    "BNB",
    "PEPE",
    "SUI",
    "TIA",
    "POL",
    "FIL",
    "TRX",
    "NEO",
    "ALGO",
    "IOST",
    "IOTA",
    "ONT",
    "QTUM",
    "THETA",
    "XLM",
    "XTZ",
    "SNX",
    "ZRX",
    "BAT",
    "SUSHI",
    "YFI",
    "CRV",
    "UMA",
    "BAND",
    "KSM",
    "TRB",
    "RSR",
    "ZIL",
    "GRT",
    "NEAR",
    "EGLD",
    "1INCH",
    "MASK",
    "CFX",
    "CHZ",
    "MANA",
    "SAND",
    "CRO",
    "LPT",
    "ICP",
    "MINA",
    "AXS",
    "YGG",
    "AGLD",
    "DYDX",
    "CELO",
    "GALA",
    "ENS",
    "IMX",
    "PEOPLE",
    "BICO",
    "API3",
    "APE",
    "GMT",
    "LUNA",
    "OP",
    "ETHW",
    "APT",
    "GMX",
    "LDO",
    "MAGIC",
    "CORE",
    "AR",
    "WOO",
    "BLUR",
    "FLOKI",
    "STX",
    "USDC",
    "ARB",
    "ORDI",
    "WLD",
    "HBAR",
    "BIGTIME",
    "GAS",
    "MEME",
    "FLOW",
    "PYTH",
    "SSV",
    "INJ",
    "AUCTION",
    "TURBO",
    "SATS",
    "METIS",
    "BONK",
    "JTO",
    "NMR",
    "LQTY",
    "JUP",
    "ZETA",
    "ONE",
    "STRK",
    "ACH",
    "ENJ",
    "RAY",
    "AEVO",
    "ETHFI",
    "W",
    "MEW",
    "WIF",
    "MERL",
    "GLM",
    "NOT",
    "ATH",
    "ZK",
    "ZRO",
    "CVX",
    "ONDO",
    "RENDER",
    "BOME",
    "POPCAT",
    "BRETT",
    "TAO",
    "HMSTR",
    "EIGEN",
    "MOODENG",
    "NEIRO",
    "GRASS",
    "ACT",
    "ARKM",
    "MORPHO",
    "MOVE",
    "ME",
    "VIRTUAL",
    "PENGU",
    "VANA",
    "FARTCOIN",
    "AIXBT",
    "BIO",
    "TRUMP",
    "S",
    "ANIME",
    "BERA",
    "LAYER",
    "KAITO",
    "PI",
    "HYPE",
    "SHELL",
    "GPS",
    "PARTI",
    "JELLYJELLY",
    "BABY",
    "WCT",
    "INIT",
    "SIGN",
    "PLUME",
    "WAL",
    "DOOD",
    "SOON",
    "HUMA",
    "A",
    "KMNO",
    "MUBARAK",
    "RESOLV",
    "HOME",
    "LA",
    "SPK",
    "SAHARA",
    "AERO",
    "H",
    "SYRUP",
    "PUMP",
    "SPX",
    "USELESS",
    "WLFI",
    "XPL",
    "LINEA",
    "OKB",
    "SKY",
    "ENA",
    "PENDLE",
    "BARD",
    "0G",
    "ASTER",
    "AVNT",
    "EDEN",
    "ORDER",
    "2Z",
    "MET",
    "MON",
    "ZORA",
    "YB",
    "COAI",
    "PROVE",
    "ZBT",
    "KGEN",
    "APR",
    "F",
    "GIGGLE",
    "ENSO",
    "OL",
    "AT",
    "RECALL",
    "CC",
    "LAB",
    "ZEN",
    "MMT",
    "TRUST",
    "DASH",
    "SAPIEN",
    "ZEC",
    "ALLO",
    "BEAT",
    "SEI",
    "SENT",
    "PIEVERSE",
    "TRUTH",
    "PIPPIN",
    "RLS",
    "STABLE",
    "NIGHT",
    "WET",
    "RAVE",
    "LIGHT",
    "LIT",
    "BREV",
    "ZKP",
    "RIVER",
    "ZAMA",
    "FOGO",
    "ACU",
    "SPACE",
    "TRIA",
    "ESP",
    "AZTEC",
    "OPN",
    "ROBO",
    "KAT",
    "BASED",
    "EDGE",
    "BSB",
    "UP",
    "KITE",
    "OFC",
    "CHIP",
    "OPG",
    "PROS",
    "UB",
    "AI",
    "BLEND",
    "MEGA",
    "BILL",
    "IRYS",
    "SLX",
    "GRAM",
    "O",
    "RE",
    "ARX",
    "NES",
    "CAP",
    "DATA",
    "VVV",
    "AEON",
    "GRVT",
    "DOS",
    "CP",
    "CASHCAT",
    "DGAI",
    "FET",
    "PONS",
    "CNPY",
    "FLOCK",
    "AKE",
    "KII",
    "XDP",
    "CT",
    "QUANT",
    "DNA",
    "AXIS",
    "BTW",
    "JCT",
    "STRN",
)

# Keyed by the catalog's instrument id (``okx_catalog_symbol``: a coin whose bare symbol
# collides with a US equity is stored as ``<COIN>-OKX``), valued by OKX's instId.
OKX_SYMBOL_MAP: dict[str, str] = {
    okx_catalog_symbol(coin): f"{coin}-USDT-SWAP" for coin in OKX_PERP_COINS
}

_DEFAULT_MAX_ATTEMPTS = 5
_DEFAULT_BACKOFF_BASE_SECONDS = 1.0

_HOUR_MS = 3_600_000
_PAGE_LIMIT = 100

# Verified live-probe floor for the liquidation-orders endpoint (see module
# docstring). Rounded DOWN from the measured ~24h30m span to stay conservative
# -- a client that claims one minute more coverage than the vendor actually
# has would misreport an outside-coverage hour as a real zero.
_LIQUIDATION_COVERAGE_DEPTH_HOURS = 24


class OkxRateLimitError(RuntimeError):
    """OKX kept returning HTTP 429 after the retry budget was exhausted."""

    def __init__(self, attempts: int) -> None:
        self.attempts = attempts
        super().__init__(
            f"OKX derivatives request still rate-limited (HTTP 429) after "
            f"{attempts} attempts; refusing to proceed. Retry later or lower the "
            "request rate."
        )


class OkxInstrumentNotFoundError(RuntimeError):
    """OKX definitively reported that this instrument or index does not exist (51001 / 51014)."""

    def __init__(self, code: str, subject: str, msg: object) -> None:
        self.code = code
        self.subject = subject
        super().__init__(f"OKX instrument/index not found (code {code}) for {subject}: {msg}")


class _OpenInterestReply(TypedDict):
    data: NotRequired[list[list[str]]]


class _LiquidationGroup(TypedDict):
    details: list[dict[str, str]]


class _LiquidationsReply(TypedDict):
    data: NotRequired[list[_LiquidationGroup]]


def check_okx_public_body_error(body: Mapping[str, object], subject: str) -> str | None:
    """Classify an OKX v5 HTTP-200 JSON body ``code`` for public read endpoints.

    - ``"0"``: success (returns ``None``).
    - ``"50011"``: in-band rate limit -> raises :class:`VenueRateLimitError` (retried on the
      rate-limit schedule; exhaustion raises :class:`OkxRateLimitError`).
    - ``50001 / 50004 / 50013 / 50026 / 51054``: transient server/timeout fault -> raises
      :class:`TransientVenueError` (retried on the transient schedule; exhaustion surfaces as
      ``ConnectionError``).
    - ``51001 / 51014``: permanent venue-coverage fact (delisted/nonexistent swap or index) ->
      raises :class:`OkxInstrumentNotFoundError` at once without retrying.
    - Any other non-``"0"`` code: returned as a permanent error message (never retried).
    """
    code = body.get("code")
    if code == OKX_CODE_SUCCESS:
        return None
    if code == OKX_CODE_RATE_LIMIT:
        raise VenueRateLimitError(
            f"OKX rate-limited (code {code}) for {subject}: {body.get('msg')}",
            retry_after_seconds=None,
        )
    if code in OKX_TRANSIENT_BODY_ERROR_CODES:
        raise TransientVenueError(f"OKX transient error {code} for {subject}: {body.get('msg')}")
    if code in OKX_INSTRUMENT_UNAVAILABLE_CODES:
        raise OkxInstrumentNotFoundError(str(code), subject, body.get("msg"))
    return f"OKX error {code} for {subject}: {body.get('msg')}"


_OKX_RATE_LIMIT_ENDPOINT = RateLimitRetryEndpoint(
    vendor="OKX",
    rate_limit_error=OkxRateLimitError,
    logger=logger,
    backoff_log_event="okx_rate_limited_backing_off",
    body_error=check_okx_public_body_error,
)


@dataclass(frozen=True)
class OkxOpenInterestRecord:
    """One hourly open-interest bar for one OKX perp symbol."""

    bar_open: datetime
    open_interest_usd: Decimal

    def __post_init__(self) -> None:
        if self.open_interest_usd < 0:
            raise ValueError(
                f"open_interest_usd for bar_open={self.bar_open.isoformat()} must be "
                f"non-negative, got {self.open_interest_usd}"
            )


@runtime_checkable
class OkxDerivativesClient(Protocol):
    """Fetches OKX perp open-interest history and hourly liquidation notionals."""

    def fetch_open_interest_history(
        self, okx_symbol: str, start: datetime, end: datetime
    ) -> list[OkxOpenInterestRecord]: ...

    def fetch_liquidation_bars(
        self, okx_symbol: str, start: datetime, end: datetime
    ) -> dict[datetime, Decimal]:
        """bar_open -> summed notional; a bar_open key present with value 0.0 IS a
        real zero-liquidations observation for a verified-covered hour. A bar_open
        NOT present as a key means outside verified coverage -- omit, never invent.
        """
        ...


def map_symbol(bare_instrument_id: str) -> str:
    """Map a bare canonical symbol (``"BTC"``) to its OKX perp instId.

    Raises plain ``KeyError`` for an unsupported symbol; the job layer
    catches it and skips that instrument (see ``okx_derivatives_job``'s
    module docstring for why this job cannot use the
    :class:`~.errors.SourceCannotServeInstrumentError` executor exemption).
    """
    return OKX_SYMBOL_MAP[bare_instrument_id]


def try_map_symbol(bare_instrument_id: str) -> str | None:
    """Non-raising twin of :func:`map_symbol`: ``None`` when ``bare_instrument_id`` is absent."""
    return OKX_SYMBOL_MAP.get(bare_instrument_id)


def _floor_hour(ts: datetime) -> datetime:
    return ts.replace(minute=0, second=0, microsecond=0)


class HttpOkxDerivativesClient:
    """Real OKX public derivatives client. No credential; ``session`` injectable."""

    def __init__(
        self,
        session: requests.Session | None = None,
        *,
        now: datetime | None = None,
        max_attempts: int = _DEFAULT_MAX_ATTEMPTS,
        backoff_base_seconds: float = _DEFAULT_BACKOFF_BASE_SECONDS,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if max_attempts <= 0:
            raise ValueError(f"max_attempts must be positive, got {max_attempts}")
        self._session = session or requests.Session()
        self._retry_policy = exponential_rate_limit_policy(max_attempts, backoff_base_seconds)
        self._sleep = sleep
        # Computed once at construction (never per fetch call), so a run's
        # notion of "inside coverage" cannot drift mid-run.
        self._now = now if now is not None else datetime.now(timezone.utc)
        self._coverage_floor = self._now - timedelta(hours=_LIQUIDATION_COVERAGE_DEPTH_HOURS)

    @property
    def now(self) -> datetime:
        """The instant this client treats as now: no row is served past it."""
        return self._now

    # -- Open interest ------------------------------------------------------ #

    def fetch_open_interest_history(
        self, okx_symbol: str, start: datetime, end: datetime
    ) -> list[OkxOpenInterestRecord]:
        """Closed hours whose open lies in ``[start, end]``, oldest first."""
        records = self._open_interest(okx_symbol, "1H", timedelta(hours=1), start, end)
        logger.info(
            "okx_open_interest_history_fetched",
            extra={"okx_symbol": okx_symbol, "records": len(records)},
        )
        return records

    def fetch_daily_open_interest(
        self, okx_symbol: str, start: datetime, end: datetime
    ) -> list[OkxOpenInterestRecord]:
        """Closed UTC days whose open lies in ``[start, end]``, oldest first."""
        return self._open_interest(okx_symbol, "1Dutc", timedelta(days=1), start, end)

    def _open_interest(
        self, okx_symbol: str, period: str, bar: timedelta, start: datetime, end: datetime
    ) -> list[OkxOpenInterestRecord]:
        # This endpoint pages back on an exclusive ``end`` and ignores ``after``.
        rows_by_ts: dict[int, list[str]] = {}
        cursor_ms = int(end.timestamp() * 1000) + 1
        start_ms = int(start.timestamp() * 1000)
        while cursor_ms > start_ms:
            params = {
                "instId": okx_symbol,
                "period": period,
                "limit": str(_PAGE_LIMIT),
                "end": str(cursor_ms),
            }
            payload: _OpenInterestReply = self._get_with_backoff(OKX_OI_HISTORY_URL, params).json()
            page_rows = payload.get("data", [])
            if not page_rows:
                break
            oldest_ms = min(int(row[0]) for row in page_rows)
            if oldest_ms >= cursor_ms:
                raise RuntimeError(
                    f"OKX {period} OI cursor did not move back for instId={okx_symbol} -- "
                    "pathological response, aborting rather than looping."
                )
            rows_by_ts.update({int(row[0]): row for row in page_rows})
            cursor_ms = oldest_ms
        records = []
        for ts_ms, row in sorted(rows_by_ts.items()):
            bar_open = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc)
            if start <= bar_open <= end and bar_open + bar <= self._now:
                records.append(
                    OkxOpenInterestRecord(
                        bar_open=bar_open,
                        open_interest_usd=parse_vendor_decimal(row[3], field="oi_usd"),
                    )
                )
        return records

    # -- Liquidations --------------------------------------------------------- #

    def fetch_liquidation_bars(
        self, okx_symbol: str, start: datetime, end: datetime
    ) -> dict[datetime, Decimal]:
        uly = okx_symbol.removesuffix("-SWAP")
        sums: dict[int, Decimal] = {}
        after: str | None = None
        # No page budget: a busy coin has far more than 50 pages in a day. The walk ends at
        # the time window, and every page must move the cursor back.
        while True:
            params: dict[str, str] = {
                "instType": "SWAP",
                "uly": uly,
                "state": "filled",
                "limit": str(_PAGE_LIMIT),
            }
            if after is not None:
                params["after"] = after
            reply: _LiquidationsReply = self._get_with_backoff(OKX_LIQUIDATIONS_URL, params).json()
            groups = reply.get("data", [])
            details = groups[0]["details"] if groups else []
            if not details:
                break
            oldest_ts = min(int(detail["ts"]) for detail in details)
            for detail in details:
                ts_ms = int(detail["ts"])
                bucket_ms = (ts_ms // _HOUR_MS) * _HOUR_MS
                notional = parse_vendor_decimal(detail["sz"], field="sz") * parse_vendor_decimal(
                    detail["bkPx"], field="bkPx"
                )
                require_float_range(notional, field="sz*bkPx", reported=notional)
                sums[bucket_ms] = sums.get(bucket_ms, Decimal(0)) + notional
            if after is not None and oldest_ts >= int(after):
                raise RuntimeError(
                    f"OKX liquidation-orders cursor did not move back for uly={uly} -- "
                    "pathological response, aborting rather than looping."
                )
            oldest_dt = datetime.fromtimestamp(oldest_ts / 1000.0, tz=timezone.utc)
            if oldest_dt <= max(start, self._coverage_floor):
                break
            after = str(oldest_ts)

        result: dict[datetime, Decimal] = {}
        bucket = _floor_hour(start)
        while bucket < end and bucket + timedelta(hours=1) <= self._now:
            if bucket >= self._coverage_floor:
                bucket_ms = int(bucket.timestamp() * 1000)
                result[bucket] = sums.get(bucket_ms, Decimal(0))
            bucket += timedelta(hours=1)
        logger.info(
            "okx_liquidation_bars_fetched",
            extra={"okx_symbol": okx_symbol, "buckets": len(result)},
        )
        return result

    # -- HTTP with backoff ---------------------------------------------------- #

    def _get_with_backoff(self, url: str, params: dict[str, str]) -> requests.Response:
        return get_retrying_rate_limit(
            _OKX_RATE_LIMIT_ENDPOINT,
            JsonGetRequest(url=url, params=params, subject=url),
            RateLimitRetryTransport(
                session=self._session,
                policy=self._retry_policy,
                sleep=self._sleep,
                pacing=None,
            ),
        )
