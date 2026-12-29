"""WalletExplorer public wallet-clustering client: per-cluster transaction pages.

- Unknown label returns ``{"found": false, "updated_to_block": ...}``: a valid result.
- ``count`` is capped at 1000; exceeding it is HTTP 200 with an in-body ``{"error": ...}``,
  raised as ``ConnectionError`` (checked before ``found``).
- A ``sent`` row has no top-level ``amount``; its externally-bound value (change excluded) is
  ``sum(outputs[].amount)`` from the same page, so no per-tx endpoint is called. If
  ``outputs`` is missing or empty, ``amount_btc=None``; the job excludes it with a warning,
  never as zero.
- Undocumented ~1 request/second limit with no 429 or error: every request, retries included,
  is paced >= 1.0 s after the previous response (monotonic ``_last_request_at``).
- ``time`` is Unix seconds, converted to tz-aware UTC. Staleness, netflow sign and bucketing
  belong to the job. ``session.get`` is the only try/except site.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
from typing import Any, Callable, Literal, NotRequired, Protocol, TypedDict, runtime_checkable

import requests

from rivus.adapters.local.rate_limit_retry_get import (
    JsonGetRequest,
    RateLimitRetryEndpoint,
    RateLimitRetryTransport,
    RequestPacing,
    exponential_rate_limit_policy,
    get_retrying_rate_limit,
)
from rivus.core.market_data.fetch.retry import VenueRetryPolicy
from rivus.core.market_data.fields.ingestion.vendor_decimal import parse_vendor_decimal

logger = logging.getLogger(__name__)

WALLETEXPLORER_WALLET_URL = "https://www.walletexplorer.com/api/1/wallet"

# Named constant per the architect's probe convention -- reused as the
# default ``caller`` value, never passed as a magic string at call sites.
WALLETEXPLORER_CALLER = "rivus-probe"

_DEFAULT_MAX_ATTEMPTS = 5
_DEFAULT_BACKOFF_BASE_SECONDS = 1.0

# WalletExplorer's own undocumented rate limit (see module docstring) -- a
# minimum spacing between requests, distinct from VenueRetryPolicy's
# after-failure backoff.
_MIN_REQUEST_INTERVAL_SECONDS = 1.0

_TxType = Literal["received", "sent"]


class WalletExplorerRateLimitError(RuntimeError):
    """WalletExplorer kept returning HTTP 429 after the retry budget was exhausted."""

    def __init__(self, attempts: int) -> None:
        self.attempts = attempts
        super().__init__(
            f"WalletExplorer request still rate-limited (HTTP 429) after "
            f"{attempts} attempts; refusing to proceed. Retry later or lower the "
            "request rate."
        )


def walletexplorer_retry_policy(max_attempts: int, backoff_base_seconds: float) -> VenueRetryPolicy:
    """The shared exponential 429 schedule, refusing a non-positive ``max_attempts`` by name."""
    if max_attempts <= 0:
        raise ValueError(f"max_attempts must be positive, got {max_attempts}")
    return exponential_rate_limit_policy(max_attempts, backoff_base_seconds)


class _WalletReply(TypedDict):
    """The not-found reply carries ``found`` and ``updated_to_block`` only."""

    found: NotRequired[bool]
    updated_to_block: int
    label: str
    wallet_id: str
    txs_count: int
    txs: list[dict[str, Any]]


def _walletexplorer_body_error(body: Mapping[str, object], subject: str) -> str | None:
    # In-body error shape (verified live): {"error": "<message>"}, HTTP 200. Checked before
    # "found", since an error body carries neither "found" nor "txs".
    if "error" in body:
        return f"WalletExplorer error for {subject}: {body['error']}"
    return None


_WALLETEXPLORER_RATE_LIMIT_ENDPOINT = RateLimitRetryEndpoint(
    vendor="WalletExplorer",
    rate_limit_error=WalletExplorerRateLimitError,
    logger=logger,
    backoff_log_event="walletexplorer_rate_limited_backing_off",
    body_error=_walletexplorer_body_error,
)


DEFAULT_WALLETEXPLORER_RETRY_POLICY = walletexplorer_retry_policy(
    _DEFAULT_MAX_ATTEMPTS, _DEFAULT_BACKOFF_BASE_SECONDS
)


@dataclass(frozen=True)
class WalletExplorerTx:
    """One transaction row from a cluster's WalletExplorer transaction page.

    ``amount_btc`` is the unsigned magnitude of this cluster's side of the
    transaction: for ``type="received"`` it is the vendor's top-level
    ``amount``; for ``type="sent"`` it is ``sum(outputs[].amount)`` (the real
    value leaving the cluster to external destinations -- see module
    docstring). ``None`` ONLY for a ``sent`` row whose real outflow amount
    could not be resolved (``outputs`` missing/empty) -- never a guessed or
    zeroed value.

    ``wallet_id`` is the counterparty cluster id (the sender, for a
    ``received`` row; the first output's destination, for a ``sent`` row) --
    descriptive metadata only, never used in netflow computation.
    """

    txid: str
    block_height: int
    time: datetime
    type: _TxType
    amount_btc: Decimal | None
    wallet_id: str

    def __post_init__(self) -> None:
        if self.block_height < 0:
            raise ValueError(
                f"block_height for txid={self.txid!r} must be non-negative, got {self.block_height}"
            )
        if self.amount_btc is not None and self.amount_btc < 0:
            raise ValueError(
                f"amount_btc for txid={self.txid!r} must be non-negative when present "
                f"(unsigned magnitude; sign is applied by the job), got {self.amount_btc}"
            )
        if self.time.tzinfo is None:
            raise ValueError(f"time for txid={self.txid!r} must be tz-aware UTC, got naive")


@dataclass(frozen=True)
class WalletExplorerClusterPage:
    """One page of a cluster's transaction history (newest-first)."""

    found: bool
    label: str
    wallet_id: str
    txs_count: int
    txs: tuple[WalletExplorerTx, ...]
    updated_to_block: int


@runtime_checkable
class WalletExplorerClient(Protocol):
    """Fetches paginated WalletExplorer cluster transaction pages."""

    def fetch_cluster_page(
        self, label: str, *, from_index: int, count: int
    ) -> WalletExplorerClusterPage: ...


def _tx_from_row(row: dict[str, Any]) -> WalletExplorerTx:
    tx_type = row["type"]
    if tx_type not in ("received", "sent"):
        raise ValueError(f"Unknown WalletExplorer tx type {tx_type!r} for txid={row.get('txid')!r}")

    if tx_type == "received":
        amount_btc: Decimal | None = parse_vendor_decimal(row["amount"], field="amount")
        counterparty_wallet_id = str(row.get("wallet_id", ""))
    else:
        outputs = row.get("outputs") or []
        if outputs:
            amount_btc = sum(
                (parse_vendor_decimal(o["amount"], field="amount") for o in outputs), Decimal(0)
            )
            counterparty_wallet_id = str(outputs[0].get("wallet_id", ""))
        else:
            amount_btc = None
            counterparty_wallet_id = ""

    return WalletExplorerTx(
        txid=row["txid"],
        block_height=int(row["block_height"]),
        time=datetime.fromtimestamp(row["time"], tz=timezone.utc),
        type=tx_type,
        amount_btc=amount_btc,
        wallet_id=counterparty_wallet_id,
    )


class HttpWalletExplorerClient:
    """Real WalletExplorer public wallet client. No credential; ``session`` injectable."""

    def __init__(
        self,
        session: requests.Session | None = None,
        *,
        retry_policy: VenueRetryPolicy = DEFAULT_WALLETEXPLORER_RETRY_POLICY,
        sleep: Callable[[float], None] = time.sleep,
        monotonic: Callable[[], float] = time.monotonic,
        caller: str = WALLETEXPLORER_CALLER,
    ) -> None:
        self._session = session or requests.Session()
        self._retry_policy = retry_policy
        self._sleep = sleep
        self._monotonic = monotonic
        self._caller = caller
        self._last_request_at: float | None = None

    def fetch_cluster_page(
        self, label: str, *, from_index: int, count: int
    ) -> WalletExplorerClusterPage:
        params = {
            "wallet": label,
            "from": str(from_index),
            "count": str(count),
            "caller": self._caller,
        }
        body: _WalletReply = self._get_with_backoff(params).json()
        if body.get("found") is False:
            return WalletExplorerClusterPage(
                found=False,
                label=label,
                wallet_id="",
                txs_count=0,
                txs=(),
                updated_to_block=int(body["updated_to_block"]),
            )
        txs = tuple(_tx_from_row(row) for row in body["txs"])
        page = WalletExplorerClusterPage(
            found=True,
            label=body["label"],
            wallet_id=body["wallet_id"],
            txs_count=int(body["txs_count"]),
            txs=txs,
            updated_to_block=int(body["updated_to_block"]),
        )
        logger.info(
            "walletexplorer_cluster_page_fetched",
            extra={"label": label, "from_index": from_index, "count": count, "txs": len(txs)},
        )
        return page

    # -- HTTP with backoff + pacing ------------------------------------------ #

    def _pace_if_needed(self) -> None:
        if self._last_request_at is None:
            return
        elapsed = self._monotonic() - self._last_request_at
        remaining = _MIN_REQUEST_INTERVAL_SECONDS - elapsed
        if remaining > 0:
            self._sleep(remaining)

    def _mark_request_sent(self) -> None:
        # A real request reached the venue -- pace subsequent attempts off this instant
        # regardless of the outcome.
        self._last_request_at = self._monotonic()

    def _get_with_backoff(self, params: dict[str, str]) -> requests.Response:
        return get_retrying_rate_limit(
            _WALLETEXPLORER_RATE_LIMIT_ENDPOINT,
            JsonGetRequest(
                url=WALLETEXPLORER_WALLET_URL,
                params=params,
                subject=f"wallet={params.get('wallet')}",
            ),
            RateLimitRetryTransport(
                session=self._session,
                policy=self._retry_policy,
                sleep=self._sleep,
                pacing=RequestPacing(
                    before_request=self._pace_if_needed, after_response=self._mark_request_sent
                ),
            ),
        )
