"""Placeholder bar source for credential-gated vendors inside the sandbox child.

The network-isolated finite child (``rivus.application.backtesting.bounded.strategy_backtest``)
runs with ``RIVUS_BAR_NO_BACKFILL=1`` and an env allowlist that deliberately
carries NO vendor credentials: every bar it reads was pre-materialized into the
scratch cache by the trusted parent, and a cache miss is a parent-coverage bug
rather than something the child may fetch its way out of.

``create_source_backed_bar_fetcher`` nevertheless constructs the per-prefix
source map eagerly, before any bar is read. Without this placeholder that
construction hard-fails for any credential-gated prefix (a US-equity vendor
prefix such as ``<vendor>_equity:SPY``) with "Missing BarFetchSource implementation for US
equity source(s)", killing a backtest whose bars are already sitting in the
scratch cache.

This source therefore satisfies construction and nothing else: it exists so a
fully-cached run does not crash at startup on a credential it will never use.

What actually keeps a real cache miss fail-loud is NOT this class. It is the
pre-existing, unconditional guard in
``rivus/application/market_data/historical_data_fetcher.py`` (``_live_fetch_disabled``),
which raises on the miss path BEFORE ``self._source.fetch_window(...)`` is ever
reached. On the sandbox child's real call chain
(``bar_provider`` -> ``HistoricalDataFetcher.fetch_bars``) that guard fires
first, so ``fetch_window`` below is unreachable while ``RIVUS_BAR_NO_BACKFILL``
is set.

The raise below is therefore a backstop, deliberately kept rather than replaced
with a silent no-op: if that upstream guard is ever weakened or a new caller
reaches a resolved source directly, this must fail loudly instead of returning
empty bars and letting a backtest run on nothing. Do not "simplify" it into a
stub that returns ``[]``.
"""

from __future__ import annotations

from datetime import datetime
from typing import List

from rivus.core.market_data.client import Bar


class NoBackfillBarSource:
    """A ``BarFetchSource`` that exists to be constructed, never called."""

    def __init__(self, source: str) -> None:
        self._source = source

    def fetch_window(
        self,
        instrument_id: str,
        start: datetime,
        end: datetime,
        frequency: str,
        **kwargs,
    ) -> List[Bar]:
        raise RuntimeError(
            f"bar backfill is disabled (RIVUS_BAR_NO_BACKFILL) but {self._source!r} "
            f"was asked for {instrument_id} {frequency} bars over {start}..{end}. "
            "The sandbox child reads only the parent's pre-materialized bar cache, "
            "so this is a parent-side coverage gap, not a missing credential."
        )
