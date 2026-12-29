"""Polymarket CLOB client with two per-instance call lanes.

Signing is ``trading.signing`` (the unified SDK); every request leaves on these lanes, never on a
shared client, where one stalled read would reset every in-flight order post.

- READ lane (``_get``, ``_delete``): one HTTP/1.1 exchange per call with its own session and
  TCP connection, in this instance's ``BoundedCaller``; the caller waits at most the budget,
  and an abandoned call's socket is shut.
- POST lane (``_post``): this instance's own ``httpx.Client(http2=True)``, never bounded by a
  worker, never retried; its connection carries only this instance's posts.

Errors keep the 4xx-vs-ambiguous split: non-200 is ``PolymarketClobApiError`` with status; a
transport failure is ``status_code=None`` carrying only the error type name (never
``str(exc)``, which embeds the request URL).
"""

from __future__ import annotations

import json
import logging
import os
import threading
from dataclasses import dataclass
from decimal import Decimal
from functools import partial
from typing import Optional, TypeVar, cast
from urllib.parse import quote, urlsplit

import httpx
import requests
from eth_account.signers.local import LocalAccount
from polymarket.models.clob import ApiKeyCreds
from polymarket.models.clob.orders import SignedOrder

from rivus.adapters.local.abandonable_http_adapter import AbandonableHTTPAdapter
from rivus.adapters.local.bounded_caller import BoundedCaller
from rivus.adapters.polymarket.game_markets.nba_helpers import _CLOB_API
from rivus.adapters.polymarket.trading import signing
from rivus.adapters.polymarket.trading.constant import (
    CLOB_API_KEY_PATH,
    CLOB_BALANCE_ALLOWANCE_PATH,
    CLOB_BOOK_PATH,
    CLOB_DERIVE_API_KEY_PATH,
    CLOB_INITIAL_CURSOR,
    CLOB_MARKET_BY_TOKEN_PATH,
    CLOB_MAX_LIST_PAGES,
    CLOB_MIDPOINT_PATH,
    CLOB_NEG_RISK_PATH,
    CLOB_OPEN_ORDERS_PATH,
    CLOB_ORDER_PATH,
    CLOB_ORDER_STATUS_PATH,
    CLOB_TICK_SIZE_PATH,
    CLOB_TRADES_PATH,
    POLYMARKET_CLOB_MAX_LIVE_CALLS,
    POLYMARKET_TRADES_END_CURSOR,
    VENUE_CLOB_CALL_TOTAL_SECONDS,
    VENUE_CLOB_CONNECT_TIMEOUT_SECONDS,
    VENUE_CLOB_READ_FAILED_LOG_EVERY,
    VENUE_CLOB_READ_FAILED_MAX_KEYS,
    VENUE_CLOB_READ_TIMEOUT_SECONDS,
)
from rivus.adapters.polymarket.trading.errors import (
    PolymarketClobApiError,
    PolymarketClobCallUnavailableError,
    PolymarketClobError,
)
from rivus.adapters.polymarket.trading.gateway_port import (
    ManagedWalletMutationDeniedError,
    managed_wallet_direct_mutation_blocked,
    require_unmanaged_direct_mutation,
)
from rivus.core.infra.process.deployed_env import require_deployed_env_for
from rivus.core.infra.storage.json_value import JsonValue
from rivus.core.market_data.errors.code import stored_class_name
from rivus.core.trading.brokers.types import (
    FUNDER_SIGNATURE_TYPE_ENV_VAR,
    FunderSignatureType,
)
from rivus.core.trading.execution.call_abandonment import CallAbandonment
from rivus.core.trading.execution.types import HttpCallBudget

logger = logging.getLogger(__name__)

# Every read-lane call: connect and per-receive timeouts applied by the
# transport, the whole exchange (DNS included) cut off at the total. Posts use
# connect/read only: a post is never cut off by a worker (see the module doc).
POLYMARKET_CLOB_CALL_BUDGET = HttpCallBudget(
    connect_seconds=VENUE_CLOB_CONNECT_TIMEOUT_SECONDS,
    read_seconds=VENUE_CLOB_READ_TIMEOUT_SECONDS,
    total_seconds=VENUE_CLOB_CALL_TOTAL_SECONDS,
)

VenuePayload = dict[str, object] | list[object] | str

GET, POST, DELETE = "GET", "POST", "DELETE"


@dataclass(frozen=True)
class _ReadRequest:
    """One read-lane HTTP exchange; ``data`` is the serialized JSON body."""

    method: str
    endpoint: str
    headers: Optional[dict]
    data: Optional[str]
    params: Optional[dict]


@dataclass(frozen=True)
class TradeQuery:
    """Which of the account's trades to read."""

    market: Optional[str] = None
    asset_id: Optional[str] = None
    after: Optional[int] = None
    maker_address: Optional[str] = None


def _object(payload: object) -> dict[str, JsonValue]:
    """An answer that must be a JSON object; anything else leaves the outcome unknown."""
    if not isinstance(payload, dict):
        raise PolymarketClobApiError(None, "the CLOB answered without a JSON object")
    return payload


def _lane_headers(method: str, headers: Optional[dict]) -> dict:
    sent = {
        **(headers or {}),
        "User-Agent": "rivus",
        "Accept": "*/*",
        "Connection": "keep-alive",
        "Content-Type": "application/json",
    }
    if method == GET:
        sent["Accept-Encoding"] = "gzip"
    return sent


class PolymarketClobClient:
    """The CLOB calls of one wallet, on this instance's two network lanes."""

    def __init__(
        self,
        *,
        host: str,
        key: Optional[str] = None,
        signature_type: Optional[FunderSignatureType] = None,
        funder: Optional[str] = None,
    ) -> None:
        self.host = host
        self._signer: Optional[LocalAccount] = signing.signer_of(key) if key else None
        self._signature_type = signature_type
        self._funder = funder
        self._creds: Optional[ApiKeyCreds] = None
        # Market parameters by token id: seeded by the caller from its contract
        # spec, else read once from the venue.
        self._tick_sizes: dict[str, str] = {}
        self._neg_risks: dict[str, bool] = {}
        self._allow_direct_mutations = True
        self._reads = BoundedCaller(
            name="polymarket-clob-read",
            max_live_workers=POLYMARKET_CLOB_MAX_LIVE_CALLS,
            unavailable=PolymarketClobCallUnavailableError,
            saturated=PolymarketClobCallUnavailableError,
        )
        self._post_client = self._new_post_client()
        # (method, endpoint, token) -> consecutive transport failures, for the
        # bounded ``polymarket_clob_read_failed`` ERROR (written by read workers).
        self._read_failures: dict[tuple[str, str, str], int] = {}
        self._read_failures_lock = threading.Lock()

    # -- credentials --

    def set_api_creds(self, creds: ApiKeyCreds) -> None:
        self._creds = creds

    def create_or_derive_api_key(self) -> ApiKeyCreds:
        """The wallet's API credentials: created, or derived when the venue has them already."""
        signer = self._require_signer()
        try:
            return self._credentials_of(
                self._post(f"{self.host}{CLOB_API_KEY_PATH}", headers=signing.l1_headers(signer))
            )
        except PolymarketClobError:
            return self.derive_api_key()

    def derive_api_key(self) -> ApiKeyCreds:
        headers = signing.l1_headers(self._require_signer())
        return self._credentials_of(
            self._get(f"{self.host}{CLOB_DERIVE_API_KEY_PATH}", headers=headers)
        )

    @staticmethod
    def _credentials_of(payload: VenuePayload) -> ApiKeyCreds:
        fields = payload if isinstance(payload, dict) else {}
        key, secret, passphrase = (fields.get(n) for n in ("apiKey", "secret", "passphrase"))
        if not (key and secret and passphrase):
            raise PolymarketClobError("the CLOB answered without API credentials")
        return signing.api_creds(str(key), str(secret), str(passphrase))

    def _require_signer(self) -> LocalAccount:
        if self._signer is None:
            raise PolymarketClobError("this CLOB client holds no private key")
        return self._signer

    def _auth(self, method: str, path: str, body: Optional[str] = None) -> dict[str, str]:
        signer = self._require_signer()
        if self._creds is None:
            raise PolymarketClobError("this CLOB client holds no API credentials")
        return signing.l2_headers(signer, self._creds, method, path, body)

    # -- market parameters --

    def seed_market(
        self, token_id: str, *, tick_size: Optional[str] = None, neg_risk: Optional[bool] = None
    ) -> None:
        if tick_size is not None:
            self._tick_sizes[token_id] = tick_size
        if neg_risk is not None:
            self._neg_risks[token_id] = neg_risk

    def seeded_market(self, token_id: str) -> tuple[Optional[str], Optional[bool]]:
        return self._tick_sizes.get(token_id), self._neg_risks.get(token_id)

    def _tick_size(self, token_id: str) -> str:
        if token_id not in self._tick_sizes:
            body = self._get(f"{self.host}{CLOB_TICK_SIZE_PATH}", params={"token_id": token_id})
            tick = body.get("minimum_tick_size") if isinstance(body, dict) else None
            if tick is None:
                raise PolymarketClobError("CLOB /tick-size answered without a tick size")
            self._tick_sizes[token_id] = str(tick)
        return self._tick_sizes[token_id]

    def _neg_risk(self, token_id: str) -> bool:
        if token_id not in self._neg_risks:
            body = self._get(f"{self.host}{CLOB_NEG_RISK_PATH}", params={"token_id": token_id})
            flag = body.get("neg_risk") if isinstance(body, dict) else None
            if not isinstance(flag, bool):
                raise PolymarketClobError("CLOB /neg-risk answered without a flag")
            self._neg_risks[token_id] = flag
        return self._neg_risks[token_id]

    # -- orders --

    def create_order(self, *, token_id: str, price: float, size: float, side: str) -> SignedOrder:
        """Sign one GTC limit order. At most reads market parameters; never posts."""
        require_deployed_env_for("PolymarketClobClient.create_order")
        signer = self._require_signer()
        if self._signature_type is None or not self._funder:
            raise PolymarketClobError("this CLOB client holds no funder wallet")
        terms = signing.OrderTerms(
            token_id=token_id,
            price=price,
            size=size,
            side=signing.order_side(side),
            tick_size=self._tick_size(token_id),
            neg_risk=self._neg_risk(token_id),
        )
        return signing.sign_limit_order(signer, self._funder, self._signature_type, terms)

    def post_order(self, order: SignedOrder) -> dict[str, JsonValue]:
        require_deployed_env_for("PolymarketClobClient.post_order")
        if self._creds is None:
            raise PolymarketClobError("this CLOB client holds no API credentials")
        body = self._serialize(signing.order_request_body(order, self._creds.key))
        headers = self._auth(POST, CLOB_ORDER_PATH, body)
        return _object(self._post(f"{self.host}{CLOB_ORDER_PATH}", headers=headers, data=body))

    def cancel_order(self, order_id: str) -> dict[str, JsonValue]:
        body = self._serialize({"orderID": order_id})
        headers = self._auth(DELETE, CLOB_ORDER_PATH, body)
        return _object(self._delete(f"{self.host}{CLOB_ORDER_PATH}", headers=headers, data=body))

    @staticmethod
    def _serialize(body: dict) -> str:
        return json.dumps(body, separators=(",", ":"), ensure_ascii=False)

    # -- account reads --

    def get_order(self, order_id: str) -> Optional[dict[str, JsonValue]]:
        """One order, or ``None`` when the venue answers ``null``."""
        if not order_id.strip() or order_id in {".", ".."}:
            raise PolymarketClobError("CLOB order_id must be a non-empty order identifier")
        path = f"{CLOB_ORDER_STATUS_PATH}{quote(order_id, safe='')}"
        answer = self._get(f"{self.host}{path}", headers=self._auth(GET, path))
        return None if answer is None else _object(answer)

    def get_open_orders(self, market: Optional[str] = None, asset_id: Optional[str] = None) -> list:
        """Every resting order, or those of one token (which needs its ``market``)."""
        filters = {"market": market, "asset_id": asset_id}
        return self._all_pages(CLOB_OPEN_ORDERS_PATH, {k: v for k, v in filters.items() if v})

    def get_trades(self) -> list:
        return self._all_pages(CLOB_TRADES_PATH, {})

    def get_trades_paginated(self, query: TradeQuery, cursor: Optional[str] = None) -> dict:
        filters = {
            "market": query.market,
            "asset_id": query.asset_id,
            "after": query.after,
            "maker_address": query.maker_address,
        }
        params = {name: value for name, value in filters.items() if value}
        response = self._page(CLOB_TRADES_PATH, params, cursor or CLOB_INITIAL_CURSOR)
        return {
            "trades": list(response.get("data") or []),
            "next_cursor": response.get("next_cursor"),
            "limit": response.get("limit"),
            "count": response.get("count"),
        }

    def get_balance_allowance(
        self, asset_type: str, token_id: Optional[str] = None
    ) -> dict[str, JsonValue]:
        if self._signature_type is None:
            raise PolymarketClobError("this CLOB client holds no funder wallet")
        params: dict[str, object] = {
            "signature_type": int(self._signature_type),
            "asset_type": asset_type,
        }
        if token_id:
            params["token_id"] = token_id
        headers = self._auth(GET, CLOB_BALANCE_ALLOWANCE_PATH)
        return _object(self._get(f"{self.host}{CLOB_BALANCE_ALLOWANCE_PATH}", headers, params))

    def get_midpoint(self, token_id: str) -> Optional[Decimal]:
        """The public midpoint, or ``None`` when the body carries none (never a default)."""
        body = self._get(f"{self.host}{CLOB_MIDPOINT_PATH}", params={"token_id": token_id})
        raw = body.get("mid") if isinstance(body, dict) else body
        return None if raw is None or raw == "" else Decimal(str(raw))

    def _page(self, path: str, params: dict, cursor: str) -> dict:
        response = self._get(
            f"{self.host}{path}",
            headers=self._auth(GET, path),
            params={**params, "next_cursor": cursor},
        )
        if not isinstance(response, dict):
            raise PolymarketClobError(f"CLOB {path} answered without a page")
        return response

    def _all_pages(self, path: str, params: dict) -> list:
        rows: list = []
        cursor = CLOB_INITIAL_CURSOR
        seen: set[str] = set()
        for _ in range(CLOB_MAX_LIST_PAGES):
            seen.add(cursor)
            response = self._page(path, params, cursor)
            data = response.get("data")
            next_cursor = response.get("next_cursor")
            if not isinstance(data, list) or not isinstance(next_cursor, str) or not next_cursor:
                raise PolymarketClobError(f"CLOB {path} page is malformed")
            rows.extend(data)
            if next_cursor == POLYMARKET_TRADES_END_CURSOR:
                return rows
            if next_cursor in seen:
                raise PolymarketClobError(f"CLOB {path} repeated pagination cursor")
            cursor = next_cursor
        raise PolymarketClobError(f"CLOB {path} did not end within {CLOB_MAX_LIST_PAGES} pages")

    # -- lanes --

    def _get(
        self, endpoint: str, headers: Optional[dict] = None, params: Optional[dict] = None
    ) -> VenuePayload:
        return self._read(_ReadRequest(GET, endpoint, headers, None, params), None)

    def disable_direct_mutations(self) -> None:
        """Permanently fence direct POST/DELETE mutations on this client instance."""
        self._allow_direct_mutations = False

    def _require_direct_mutation_allowed(self, operation: str) -> None:
        if not self._allow_direct_mutations:
            raise ManagedWalletMutationDeniedError(
                f"PolymarketClobClient.{operation}", reason="read_only_client"
            )
        if managed_wallet_direct_mutation_blocked():
            raise ManagedWalletMutationDeniedError(
                f"PolymarketClobClient.{operation}", reason="managed_wallet_fence"
            )

    def _delete(
        self,
        endpoint: str,
        headers: Optional[dict] = None,
        data: Optional[str] = None,
        params: Optional[dict] = None,
    ) -> VenuePayload:
        # DELETE is a mutation operation even though it uses the bounded read transport.
        self._require_direct_mutation_allowed("_delete")
        return self._read(_ReadRequest(DELETE, endpoint, headers, data, params), None)

    def _post(
        self,
        endpoint: str,
        headers: Optional[dict] = None,
        data: Optional[str] = None,
        params: Optional[dict] = None,
    ) -> VenuePayload:
        self._require_direct_mutation_allowed("_post")
        # Never retried and never run in a worker: an abandoned post may still
        # reach the venue.
        request_headers = _lane_headers(POST, headers)
        post_failure: str | None = None
        try:
            response = self._post_client.post(
                endpoint,
                headers=request_headers,
                content=None if data is None else data.encode("utf-8"),
                params=params,
            )
        except httpx.RequestError as exc:  # sanctioned: venue order post (network I/O)
            post_failure = stored_class_name(exc)
        if post_failure is not None:
            logger.error("polymarket_clob_post_failed", extra={"error_type": post_failure})
            raise PolymarketClobApiError(None, post_failure) from None
        return self._payload(response.status_code, response.content)

    def order_book(self, token_id: str, timeout_seconds: float) -> VenuePayload:
        """Raw order-book payload for one token, cut off at ``timeout_seconds``."""
        return self._read(
            _ReadRequest(GET, f"{self.host}{CLOB_BOOK_PATH}", None, None, {"token_id": token_id}),
            timeout_seconds,
        )

    def order_number(self, signed: SignedOrder) -> str:
        """The number the CLOB gives this order: the EIP-712 hash of the order without its
        signature, over the exchange contract it was signed for."""
        return signing.order_number(signed, neg_risk=self._neg_risk(str(signed.token_id)))

    def condition_id(self, token_id: str) -> str:
        """The market (condition id) a token belongs to, from ``/markets-by-token``."""
        result = self._get(f"{self.host}{CLOB_MARKET_BY_TOKEN_PATH}{quote(token_id, safe='')}")
        condition = cast(dict[str, str], result)["condition_id"]
        if not condition:
            raise PolymarketClobError(f"failed to resolve condition id for token {token_id[:20]}")
        return condition

    def close(self) -> None:
        """Release the post lane's connection pool (a short-lived probe client)."""
        self._post_client.close()

    def live_reads(self) -> int:
        """Read-lane workers alive: in flight, or abandoned and still blocked."""
        return self._reads.live_workers()

    def _read(self, request: _ReadRequest, timeout_seconds: Optional[float]) -> VenuePayload:
        budget = POLYMARKET_CLOB_CALL_BUDGET
        return self._reads.call(
            partial(self._exchange, request, budget),
            budget.total_seconds if timeout_seconds is None else timeout_seconds,
        )

    def _exchange(
        self, request: _ReadRequest, budget: HttpCallBudget, abandonment: CallAbandonment
    ) -> VenuePayload:
        """One read-lane HTTP exchange, inside a worker (see the module doc)."""
        method, endpoint, params = request.method, request.endpoint, request.params
        data = None if request.data is None else request.data.encode("utf-8")
        try:
            with requests.Session() as session:
                # The environment supplies ONLY the proxy settings:
                # ``trust_env`` would also add an Authorization header from
                # netrc and swap the CA bundle (security review round 1).
                session.trust_env = False
                transport = self._read_transport(abandonment)
                session.mount("https://", transport)
                session.mount("http://", transport)
                response = session.request(
                    method,
                    endpoint,
                    headers=_lane_headers(method, request.headers),
                    params=params,
                    timeout=(budget.connect_seconds, budget.read_seconds),
                    proxies=requests.utils.get_environ_proxies(endpoint),
                    # Never followed: a
                    # redirect would carry the L2 headers (and a cancel body)
                    # to the Location host. A 3xx is a venue error (status).
                    allow_redirects=False,
                    data=data,
                )
        except requests.RequestException as exc:  # sanctioned: venue read (network I/O)
            self._log_read_failure(method, endpoint, params, stored_class_name(exc))
            raise PolymarketClobApiError(None, stored_class_name(exc)) from None
        status = response.status_code
        if status >= 500 or status == 429:
            # The venue (or its edge) is failing or shedding load: a failure
            # for the count, like a transport error (security review round 1).
            self._log_read_failure(method, endpoint, params, f"http_{status}")
        else:
            # Any other answer, a 4xx included, shows the venue answering normally.
            with self._read_failures_lock:
                self._read_failures.pop(self._read_key(method, endpoint, params), None)
        return self._payload(response.status_code, response.content)

    @staticmethod
    def _read_key(method: str, endpoint: str, params: Optional[dict]) -> tuple[str, str, str]:
        """(method, first path segment, token) of one read. Only the first
        segment: ``create_order``'s reads and ``get_order`` put full token,
        condition, builder-code and order ids in the path
        (``/markets-by-token/<token>``, ``/data/order/<id>``), which the log must
        not carry. The token query parameter is truncated as the adapter logs it."""
        path = "/" + urlsplit(endpoint).path.lstrip("/").split("/", 1)[0]
        token = str(params["token_id"])[:20] if params and "token_id" in params else ""
        return method, path, token

    def _log_read_failure(
        self, method: str, endpoint: str, params: Optional[dict], error_type: str
    ) -> None:
        """ERROR on the first consecutive failure of one read and every
        ``VENUE_CLOB_READ_FAILED_LOG_EVERY``-th after it, with the exact
        count. The counters are LRU-capped at ``VENUE_CLOB_READ_FAILED_MAX_KEYS``."""
        key = self._read_key(method, endpoint, params)
        with self._read_failures_lock:
            count = self._read_failures.pop(key, 0) + 1
            if len(self._read_failures) >= VENUE_CLOB_READ_FAILED_MAX_KEYS:
                del self._read_failures[next(iter(self._read_failures))]
            self._read_failures[key] = count
        if count % VENUE_CLOB_READ_FAILED_LOG_EVERY == 1 or (VENUE_CLOB_READ_FAILED_LOG_EVERY == 1):
            logger.error(
                "polymarket_clob_read_failed",
                extra={
                    "method": method,
                    "endpoint": key[1],
                    "token": key[2],
                    "error_type": error_type,
                    "consecutive_failures": count,
                },
            )

    @staticmethod
    def _payload(status_code: int, content: bytes) -> VenuePayload:
        """The JSON body of a 200, else its text; any other status raises with that body.
        ``content`` is already decoded, so no Content-Encoding is carried over."""
        response = httpx.Response(status_code, content=content)
        if status_code != 200:
            try:
                refusal: object = response.json()
            except ValueError:
                refusal = response.text
            raise PolymarketClobApiError(status_code, refusal)
        try:
            payload: VenuePayload = response.json()
        except ValueError:
            return response.text
        return payload

    @staticmethod
    def _read_transport(abandonment: CallAbandonment) -> requests.adapters.HTTPAdapter:
        return AbandonableHTTPAdapter(abandonment)

    @staticmethod
    def _new_post_client() -> httpx.Client:
        budget = POLYMARKET_CLOB_CALL_BUDGET
        return httpx.Client(
            http2=True, timeout=httpx.Timeout(budget.read_seconds, connect=budget.connect_seconds)
        )


ClobClientT = TypeVar("ClobClientT", bound=PolymarketClobClient)


def build_read_only_clob_client(client_cls: type[ClobClientT]) -> ClobClientT:
    """Build a public read-only Polymarket CLOB client with zero signing or API credentials.

    Used inside a fenced engine child whose order submissions, cancellations, and
    authenticated reads execute exclusively through the server-side mutation gateway.
    """
    client = client_cls(host=_CLOB_API)
    client.disable_direct_mutations()
    return client


def build_clob_client(client_cls: type[ClobClientT]) -> ClobClientT:
    """Build an authenticated Polymarket CLOB client from the process credentials.

    Reads credentials strictly from ``os.environ``; never loads dotenv files into the process.
    """
    require_unmanaged_direct_mutation("build_clob_client")

    client = client_cls(
        host=_CLOB_API,
        key=os.environ["POLY_PRIVATE_KEY"],
        signature_type=FunderSignatureType.from_stored(
            os.environ.get(FUNDER_SIGNATURE_TYPE_ENV_VAR)
        ),
        funder=os.environ["POLY_FUNDER_ADDRESS"],
    )
    client.set_api_creds(client.create_or_derive_api_key())
    return client
