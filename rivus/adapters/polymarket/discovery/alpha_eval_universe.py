"""Alpha-eval ``prediction_universes`` resolution: the
Polymarket catalog and discovery it builds.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from typing import Any

from rivus.adapters.polymarket.discovery.spec_discovery import PolymarketSpecDiscovery
from rivus.adapters.polymarket.discovery.universe_resolver import (
    UniverseResolveContext,
    resolve_prediction_universe_filters,
)
from rivus.adapters.polymarket.game_markets.stored_coverage_ensure import (
    PRODUCTION_STORED_COVERAGE_ENSURE,
)
from rivus.adapters.polymarket.market_data.client import PolymarketDataClient
from rivus.core.infra.storage.json_value import JsonValue
from rivus.core.market_data.paths import get_storage_backend, get_trading_bot_root
from rivus.core.prediction_markets.contracts.types import PredictionContractSubtype
from rivus.core.prediction_markets.discovery.catalog_refresh import (
    CatalogRefreshMode,
    CatalogRefreshRequest,
    CatalogSources,
)
from rivus.core.prediction_markets.discovery.historical_spec_catalog import HistoricalSpecCatalog
from rivus.core.prediction_markets.discovery.prediction_universe_filter import (
    PredictionUniverseFilter,
)
from rivus.core.prediction_markets.discovery.types import (
    IntradayBackfillRange,
    SpecDiscoveryConfig,
)
from rivus.core.prediction_markets.scoring_token_budget import ScoringTokenBudget
from rivus.core.research.analysis.signal_coverage import resolve_declared_window_end


def resolve_alpha_eval_universe(
    *,
    prediction_universes: list[dict[str, JsonValue]],
    window_start: str,
    window_end: str,
    bar_frequency: str,
    scoring_token_budget: ScoringTokenBudget,
) -> list[str]:
    """Resolve the declared prediction universes to instrument ids over the IS window."""
    start_dt = datetime.fromisoformat(window_start).replace(tzinfo=timezone.utc)
    # The declared window END resolves at its single owner, never here: a bare
    # ``YYYY-MM-DD`` means the LAST bar of that day at this panel's frequency.
    end_dt = resolve_declared_window_end(window_end, frequency=bar_frequency).to_pydatetime()
    poly_client = PolymarketDataClient()

    def load_catalog_from_store() -> list[Any]:
        return HistoricalSpecCatalog(storage_backend=get_storage_backend()).load_all()

    def load_catalog(request: CatalogRefreshRequest) -> list[Any]:
        asyncio.run(poly_client.connect())
        try:
            discovery = PolymarketSpecDiscovery(
                client=poly_client,
                storage_backend=get_storage_backend(),
                config=SpecDiscoveryConfig(),
                seed_path=get_trading_bot_root() / "prediction_markets" / "spec_seed.json",
            )
            if request.mode == CatalogRefreshMode.ROLLING_WINDOW:
                # Gap confined to fixed-cadence rolling direction strips: fetch
                # only the window's aligned buckets by exact slug (the walk is
                # complete for the window) and union them with the already-covered
                # store catalog — no full-history sweep of every closed BTC/ETH
                # market.
                specs_by_id = {spec.instrument_id: spec for spec in load_catalog_from_store()}
                for filt_dict in prediction_universes:
                    filt = PredictionUniverseFilter.from_dict(filt_dict)
                    if (
                        filt.underlying is not None
                        and filt.contract_subtype == PredictionContractSubtype.DIRECTION
                        and filt.min_duration_minutes is not None
                        and filt.max_duration_minutes is not None
                        and filt.min_duration_minutes == filt.max_duration_minutes
                    ):
                        # best_effort=False: trusted-parent alpha-eval universe
                        # resolution (real credentials); the sibling
                        # ``load_catalog`` below is likewise fail-loud, so a
                        # swallowed durable-store write here would be an
                        # inconsistent silent gap, not the credential-scrubbed
                        # sandbox case best-effort exists for.
                        for spec in discovery.backfill_intraday_direction_specs(
                            span=IntradayBackfillRange(
                                underlying=filt.underlying,
                                duration_minutes=filt.min_duration_minutes,
                                start=request.backtest_start_dt,
                                end=request.backtest_end_dt,
                            ),
                            best_effort=False,
                        ):
                            specs_by_id[spec.instrument_id] = spec
                return list(specs_by_id.values())
            return discovery.load_catalog(include_closed=True)
        finally:
            asyncio.run(poly_client.disconnect())

    resolved = resolve_prediction_universe_filters(
        prediction_universes,
        # user_id intentionally omitted: this in-process CLI resolution is
        # short-circuited by both current callers before prediction_universes
        # reaches the LLM-scored (described_events) branch (see
        # _resolve_alpha_eval_universe's docstring and alpha_eval.py's Batch
        # preflight, which documents having no user_id at all). If either
        # caller's short-circuit is ever removed, thread cfg["user_id"] (in
        # scope in the enclosing run_alpha_eval_config) through here too.
        UniverseResolveContext(
            backtest_start=window_start,
            backtest_end=window_end,
            backtest_start_dt=start_dt,
            backtest_end_dt=end_dt,
            nba_prices_parquet_path=None,
            bar_frequency=bar_frequency,
            stored_coverage_ensure=PRODUCTION_STORED_COVERAGE_ENSURE,
            scoring_token_budget=scoring_token_budget,
        ),
        catalogs=CatalogSources(load_catalog_from_store, load_catalog),
        # Alpha-eval's compute universe is the filters alone. This CLI config has
        # no static instrument list, so an empty game filter must still fail.
        static_instruments=(),
    )
    if not resolved.instrument_ids:
        raise SystemExit("prediction_universes resolved to an empty compute IC universe")
    return resolved.instrument_ids
