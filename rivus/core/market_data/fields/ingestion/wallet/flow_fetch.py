"""A wallet's fills over a fetch window, from a connected prediction-venue wallet client."""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta, timezone
from typing import Callable

from rivus.core.market_data.fields.ingestion.wallet.flow_fill_classification import (
    classify_wallet_fills,
)
from rivus.core.market_data.fields.ingestion.wallet.follow_connectors import WalletActivityClient
from rivus.core.market_data.fields.ingestion.wallet.types import (
    WalletFetchWindow,
    WalletFillsWindow,
)
from rivus.core.prediction_markets.data.wallet_trade import WalletTrade
from rivus.core.prediction_markets.discovery.types import ConditionSpecs

logger = logging.getLogger(__name__)


def fetch_wallet_fills_by_day(
    fetch: Callable[[int, int], list[WalletTrade]],
    start: datetime,
    end: datetime,
) -> list[WalletTrade]:
    """Every fill in ``[start, end)``, fetched in windows split at UTC midnight, oldest-first.

    One UTC day bounds each request (the v2 feed is cursor-paged with no row ceiling,
    so this is only a request-size choice).
    """
    trades: list[WalletTrade] = []
    lo = start
    while lo < end:
        next_midnight = datetime(lo.year, lo.month, lo.day, tzinfo=timezone.utc) + timedelta(days=1)
        hi = min(end, next_midnight)
        trades.extend(fetch(int(lo.timestamp()), int(hi.timestamp())))
        lo = hi
    return trades


def client_fill_fetcher(
    client: WalletActivityClient, wallet: str
) -> Callable[[int, int], list[WalletTrade]]:
    """``(start_ts, end_ts) -> fills`` over a connected client's ``/activity`` pager."""

    def _fetch(start_ts: int, end_ts: int) -> list[WalletTrade]:
        return asyncio.run(client.get_wallet_trade_activity(wallet, start_ts, end_ts))

    return _fetch


def fetch_wallet_fills_window(
    *,
    client: WalletActivityClient,
    window: WalletFetchWindow,
    resolve_specs: Callable[[frozenset[str]], ConditionSpecs],
    max_unmapped_fill_share: float,
    before_each_day_fetch: Callable[[], None],
) -> WalletFillsWindow:
    """``window.wallet``'s fills over UTC days ``[window.start, window.end]`` and their markets'
    specs, validated only.

    Raises on any fetch failure or truncated day and on more than ``max_unmapped_fill_share``
    of the fills in markets Gamma did not return or parse (a fill in an undated market is
    ineligible, not unmapped). ``before_each_day_fetch`` runs before every one-day call. The one
    fetch behind the flow series and the positions history alike.
    """
    day_fetcher = client_fill_fetcher(client, window.wallet)

    def paced_fetch(start_ts: int, end_ts: int) -> list[WalletTrade]:
        before_each_day_fetch()
        return day_fetcher(start_ts, end_ts)

    trades = fetch_wallet_fills_by_day(
        paced_fetch,
        datetime(window.start.year, window.start.month, window.start.day, tzinfo=timezone.utc),
        datetime(window.end.year, window.end.month, window.end.day, tzinfo=timezone.utc)
        + timedelta(days=1),
    )
    resolved = resolve_specs(frozenset(t.condition_id.lower() for t in trades))
    specs_by_condition = {spec.condition_id.lower(): spec for spec in resolved.specs}
    classification = classify_wallet_fills(
        trades, specs_by_condition.keys(), resolved.undated_conditions
    )
    if trades and classification.n_unmapped / len(trades) > max_unmapped_fill_share:
        raise RuntimeError(
            f"{classification.n_unmapped} of {len(trades)} fills of wallet {window.wallet} over "
            f"{window.start.isoformat()}..{window.end.isoformat()} are in markets Gamma did "
            f"not return or parse, above max_unmapped_fill_share={max_unmapped_fill_share}; "
            "refusing to store an understated flow."
        )
    if classification.ineligible:
        logger.warning(
            "polymarket_wallet_flow_ineligible_fills",
            extra={
                "wallet": window.wallet,
                "n_ineligible_fills": classification.n_ineligible,
                "condition_ids": [c for c, _ in classification.ineligible],
            },
        )
    return WalletFillsWindow(
        trades=trades, specs_by_condition=specs_by_condition, classification=classification
    )
