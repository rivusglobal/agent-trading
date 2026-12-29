"""Reads a wallet's real ERC-1155 balance changes in one Polygon transaction."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from decimal import Decimal
from typing import Any

import requests

from rivus.adapters.polymarket.market_data.constant import (
    CTF_SHARE_UNITS_PER_SHARE,
    ERC1155_TRANSFER_BATCH_TOPIC,
    ERC1155_TRANSFER_SINGLE_TOPIC,
    POLYGON_CTF_CONTRACT,
    POLYGON_RPC_ATTEMPTS_PER_ENDPOINT,
    POLYGON_RPC_RETRY_BASE_SECONDS,
    POLYGON_RPC_TIMEOUT_SECONDS,
)
from rivus.adapters.polymarket.market_data.receipt_store import CtfReceiptStore
from rivus.core.market_data.errors.code import stored_class_name
from rivus.core.prediction_markets.data.ctf_log import CtfLog
from rivus.core.prediction_markets.data.wallet_token_delta import WalletTokenDelta

_WORD = 64  # hex characters of one ABI word
_TRANSIENT_STATUSES = frozenset({429, 500, 502, 503, 504})


class PolygonCtfReceiptReader:
    """A wallet's per-token net balance change in one transaction, from the conditional-tokens
    contract's TransferSingle and TransferBatch logs (a mint is a transfer from the zero address,
    a burn a transfer to it).

    The transaction's conditional-tokens logs come from ``store`` when it holds them, otherwise
    from ``eth_getTransactionReceipt`` on ``rpc_urls`` in order and are stored: a receipt is
    immutable, so each transaction is fetched at most once per store. Deltas are always decoded
    from the stored logs on read, never stored."""

    def __init__(
        self,
        session: requests.Session,
        store: CtfReceiptStore,
        rpc_urls: tuple[str, ...],
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not rpc_urls:
            raise ValueError("PolygonCtfReceiptReader requires at least one rpc url")
        self._session = session
        self._store = store
        self._rpc_urls = rpc_urls
        self._sleep = sleep

    def wallet_token_deltas(
        self, transaction_hash: str, wallet: str
    ) -> tuple[WalletTokenDelta, ...]:
        """The non-zero net token changes of ``wallet`` in the transaction; raises when no
        endpoint has the receipt, the transaction failed, or every endpoint errors."""
        logs = self._store.get(transaction_hash)
        if logs is None:
            receipt = self._fetch_receipt(transaction_hash)
            logs = tuple(log for log in map(CtfLog.parse, receipt["logs"]) if _is_ctf_contract(log))
            self._store.put(transaction_hash, receipt["blockHash"], logs)
        return _net_deltas(logs, wallet)

    def _fetch_receipt(self, transaction_hash: str) -> dict[str, Any]:
        outcomes: list[str] = []
        for url in self._rpc_urls:
            receipt, outcome = self._request_receipt(url, transaction_hash)
            if receipt is not None:
                if int(receipt["status"], 16) != 1:
                    raise RuntimeError(f"Polygon transaction {transaction_hash} failed")
                return receipt
            outcomes.append(f"{url}: {outcome}")
        raise RuntimeError(
            f"Polygon receipt of {transaction_hash} not available from any endpoint: "
            + "; ".join(outcomes)
        )

    def _request_receipt(
        self, url: str, transaction_hash: str
    ) -> tuple[dict[str, Any] | None, str]:
        """The receipt and ``""``, or ``None`` and what went wrong. A transient failure is retried
        with exponential backoff up to ``POLYGON_RPC_ATTEMPTS_PER_ENDPOINT`` attempts."""
        outcome = ""
        for attempt in range(1, POLYGON_RPC_ATTEMPTS_PER_ENDPOINT + 1):
            if attempt > 1:
                self._sleep(POLYGON_RPC_RETRY_BASE_SECONDS * 2 ** (attempt - 2))
            try:
                response = self._session.post(
                    url,
                    json={
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "eth_getTransactionReceipt",
                        "params": [transaction_hash],
                    },
                    timeout=POLYGON_RPC_TIMEOUT_SECONDS,
                )
                status = response.status_code
                if status in _TRANSIENT_STATUSES:
                    outcome = f"HTTP {status}"
                    continue
                if status != 200:
                    return None, f"HTTP {status}"
                body = response.json()
            except (requests.RequestException, ValueError) as exc:
                outcome = f"{stored_class_name(exc)}: {exc}"
                continue
            if body.get("result") is None:
                return None, f"no receipt ({body.get('error', 'result null')})"
            return body["result"], ""
        return None, f"{outcome} after {POLYGON_RPC_ATTEMPTS_PER_ENDPOINT} attempts"


def _is_ctf_contract(log: CtfLog) -> bool:
    return log.address.removeprefix("0x").lower() == POLYGON_CTF_CONTRACT


def _net_deltas(logs: Sequence[CtfLog], wallet: str) -> tuple[WalletTokenDelta, ...]:
    wallet_int = int(wallet, 16)
    net: dict[int, int] = {}
    for log in logs:
        if not _is_ctf_contract(log):
            continue
        topics = [t.removeprefix("0x") for t in log.topics]
        data = log.data[2:]
        if topics[0] == ERC1155_TRANSFER_SINGLE_TOPIC:
            ids = [int(data[:_WORD], 16)]
            values = [int(data[_WORD : 2 * _WORD], 16)]
        elif topics[0] == ERC1155_TRANSFER_BATCH_TOPIC:
            ids = _uint_array(data, int(data[:_WORD], 16) * 2)
            values = _uint_array(data, int(data[_WORD : 2 * _WORD], 16) * 2)
        else:
            continue
        sender, receiver = int(topics[2], 16), int(topics[3], 16)
        for token_id, value in zip(ids, values, strict=True):
            if receiver == wallet_int:
                net[token_id] = net.get(token_id, 0) + value
            if sender == wallet_int:
                net[token_id] = net.get(token_id, 0) - value
    return tuple(
        WalletTokenDelta(str(token_id), Decimal(raw) / CTF_SHARE_UNITS_PER_SHARE)
        for token_id, raw in sorted(net.items())
        if raw != 0
    )


def _uint_array(data: str, offset: int) -> list[int]:
    length = int(data[offset : offset + _WORD], 16)
    start = offset + _WORD
    return [int(data[start + i * _WORD : start + (i + 1) * _WORD], 16) for i in range(length)]
