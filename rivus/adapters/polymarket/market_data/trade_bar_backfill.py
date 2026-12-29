"""Standard library for backfilling Polymarket trade-derived OHLCV into durable cache."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from rivus.adapters.local.storage.local_backend import LocalStorageBackend
from rivus.adapters.polymarket.discovery.spec_discovery import PolymarketSpecDiscovery
from rivus.adapters.polymarket.market_data.backfill_types import (
    BackfillRuntime,
    BackfillStatus,
    CatalogDiscovery,
    SpecSelection,
)
from rivus.adapters.polymarket.market_data.bar_source import PolymarketBarSource
from rivus.adapters.polymarket.market_data.durable_bar_cache import (
    TieredDurableCache,
    default_durable_cache,
)
from rivus.adapters.polymarket.market_data.errors import PolymarketFeedHorizonError
from rivus.core.market_data.bars.bar_builder import Frequency, bar_interval
from rivus.core.market_data.bars.freshness import BAR_COMPLETENESS_LAG
from rivus.core.market_data.errors.code import stored_class_name
from rivus.core.market_data.paths import get_storage_backend
from rivus.core.prediction_markets.contracts.fetch_window import contract_fetch_window
from rivus.core.prediction_markets.contracts.prediction_contract_spec import PredictionContractSpec
from rivus.core.prediction_markets.contracts.spec_registry import PredictionContractSpecRegistry
from rivus.core.prediction_markets.contracts.types import PredictionContractSubtype
from rivus.core.prediction_markets.discovery.historical_spec_catalog import HistoricalSpecCatalog
from rivus.core.prediction_markets.discovery.types import IntradayBackfillRange, SpecDiscoveryConfig

logger = logging.getLogger(__name__)


class CatalogSpecLoader:
    def __init__(self, specs: list[PredictionContractSpec]) -> None:
        self._specs = specs

    def load(self) -> list[PredictionContractSpec]:
        return list(self._specs)


@dataclass(frozen=True)
class ContractBackfillResult:
    instrument_id: str
    slug: str | None
    bounded_start: str
    bounded_end: str
    trade_count: int
    bar_count: int
    total_volume: float
    distinct_hl_bars: int
    example_bar: dict[str, float] | None
    status: BackfillStatus
    detail: str | None = None


@dataclass(frozen=True)
class CatalogBackfillResult:
    underlying: str
    duration_minutes: int
    frequency: str
    start: str
    end: str
    catalog_matches: int
    written: int
    skipped_covered: int
    zero_bars: int
    fetched_not_durable: int
    outside_feed_horizon: int
    total_trades: int
    total_bars: int
    contracts: list[ContractBackfillResult]
    failed: int = 0
    #: UTC dates the spec-discovery window gave up on, ``{date, reason}`` (standing order 13).
    skipped_intraday_dates: list[dict[str, str]] = field(default_factory=list)


def count_failed_or_raise(results: Sequence[ContractBackfillResult]) -> int:
    """Count FAILED contracts (one summary warning); raise only when no contract was usable.

    A failed contract is reported with its reason and the rest are written. If some failed and
    none produced anything usable (written, covered, zero bars), that is a systematic fault
    (wrong frequency, a broken feed), not a bad game.
    """
    failed = [row for row in results if row.status == BackfillStatus.FAILED]
    productive = {
        BackfillStatus.WRITTEN,
        BackfillStatus.SKIPPED_COVERED,
        BackfillStatus.ZERO_BARS,
        BackfillStatus.FETCHED_NOT_DURABLE,
    }
    if failed:
        logger.warning(
            "backfill_contracts_failed",
            extra={"failed_count": len(failed), "contract_count": len(results)},
        )
    if failed and not any(row.status in productive for row in results):
        raise RuntimeError(
            f"no usable contract: {len(failed)} of {len(results)} failed to backfill "
            f"(first: {failed[0].detail})"
        )
    return len(failed)


def example_bar(bars: list[Any]) -> dict[str, float] | None:
    for bar in bars:
        if bar.high != bar.low:
            return {
                "open": float(bar.open),
                "high": float(bar.high),
                "low": float(bar.low),
                "close": float(bar.close),
            }
    if bars:
        bar = bars[0]
        return {
            "open": float(bar.open),
            "high": float(bar.high),
            "low": float(bar.low),
            "close": float(bar.close),
        }
    return None


def build_durable_cache(
    storage: Literal["prod", "local"],
    *,
    output_root: Path,
    slug: str | None,
) -> TieredDurableCache:
    if storage == "prod":
        return default_durable_cache()
    if storage == "local":
        if not slug:
            raise ValueError("--storage local requires --slug (one contract per local root)")
        root = output_root / slug / "durable"
        return TieredDurableCache((LocalStorageBackend(root_dir=root),))
    raise ValueError(f"unsupported storage: {storage!r}")


def matching_specs(
    specs: list[PredictionContractSpec],
    selection: SpecSelection,
) -> list[PredictionContractSpec]:
    matched = [
        spec
        for spec in specs
        if spec.underlying == selection.underlying
        and spec.contract_subtype == PredictionContractSubtype.DIRECTION
        and spec.duration_minutes == selection.duration_minutes
        and spec.expiry >= selection.start
        and spec.market_start < selection.end
        and (selection.slug is None or spec.slug == selection.slug)
        and (selection.instrument_id is None or spec.instrument_id == selection.instrument_id)
    ]
    matched.sort(key=lambda spec: (spec.expiry, spec.instrument_id))
    return matched


async def backfill_contract(
    *,
    spec: PredictionContractSpec,
    frequency: str,
    source: PolymarketBarSource,
    runtime: BackfillRuntime,
    combined_tape: bool = False,
) -> ContractBackfillResult:
    bounded_start, bounded_end = contract_fetch_window(spec, spec.market_start, spec.expiry)
    if runtime.skip_covered:
        existing = runtime.durable_cache.read_covering(
            spec.instrument_id, frequency, bounded_start, bounded_end
        )
        if existing is not None:
            _, bars = existing
            return ContractBackfillResult(
                instrument_id=spec.instrument_id,
                slug=spec.slug,
                bounded_start=bounded_start.isoformat(),
                bounded_end=bounded_end.isoformat(),
                trade_count=0,
                bar_count=len(bars),
                total_volume=sum(float(bar.volume) for bar in bars),
                distinct_hl_bars=sum(1 for bar in bars if bar.high != bar.low),
                example_bar=example_bar(bars),
                status=BackfillStatus.SKIPPED_COVERED,
            )

    try:
        if combined_tape:
            trades = await runtime.client.get_trades_combined(
                condition_id=spec.condition_id,
                yes_token_id=spec.yes_token_id,
                no_token_id=spec.no_token_id,
                start_ts=int(bounded_start.timestamp()),
                end_ts=int(bounded_end.timestamp()),
            )
        else:
            trades = await runtime.client.get_trades(
                condition_id=spec.condition_id,
                yes_token_id=spec.yes_token_id,
                start_ts=int(bounded_start.timestamp()),
                end_ts=int(bounded_end.timestamp()),
            )
        bars = await asyncio.to_thread(
            source.fetch_window,
            spec.instrument_id,
            bounded_start,
            bounded_end,
            frequency,
        )
    except PolymarketFeedHorizonError as exc:
        logger.warning(
            "backfill_contract_outside_feed_horizon",
            extra={
                "instrument_id": spec.instrument_id,
                "slug": spec.slug,
                "condition_id": exc.condition_id,
                "start_ts": exc.start_ts,
                "horizon_start_ts": exc.horizon_start_ts,
            },
        )
        return ContractBackfillResult(
            instrument_id=spec.instrument_id,
            slug=spec.slug,
            bounded_start=bounded_start.isoformat(),
            bounded_end=bounded_end.isoformat(),
            trade_count=0,
            bar_count=0,
            total_volume=0.0,
            distinct_hl_bars=0,
            example_bar=None,
            status=BackfillStatus.OUTSIDE_FEED_HORIZON,
            detail=str(exc),
        )
    except ValueError as exc:
        # One game's bad trade row or invalid payload (a ValueError). A 5xx/429 outage is a
        # RuntimeError and still propagates: it says nothing about this contract (SO-13).
        logger.warning(
            "backfill_contract_failed",
            extra={
                "instrument_id": spec.instrument_id,
                "slug": spec.slug,
                "error_class": stored_class_name(exc),
            },
        )
        return ContractBackfillResult(
            instrument_id=spec.instrument_id,
            slug=spec.slug,
            bounded_start=bounded_start.isoformat(),
            bounded_end=bounded_end.isoformat(),
            trade_count=0,
            bar_count=0,
            total_volume=0.0,
            distinct_hl_bars=0,
            example_bar=None,
            status=BackfillStatus.FAILED,
            detail=stored_class_name(exc),
        )
    if not bars:
        return ContractBackfillResult(
            instrument_id=spec.instrument_id,
            slug=spec.slug,
            bounded_start=bounded_start.isoformat(),
            bounded_end=bounded_end.isoformat(),
            trade_count=len(trades),
            bar_count=0,
            total_volume=0.0,
            distinct_hl_bars=0,
            example_bar=None,
            status=BackfillStatus.ZERO_BARS,
            detail=(f"source produced 0 bars in bounded window (trades fetched: {len(trades)})"),
        )

    final_horizon = runtime.now - BAR_COMPLETENESS_LAG
    if spec.expiry <= final_horizon:
        durable_end = bounded_end
    else:
        durable_end = min(bounded_end, final_horizon)
    # Durable completeness is keyed on the bar's END/actionable instant
    # (start-aligned bars).
    durable_bars = [
        bar for bar in bars if bar_interval(bar.timestamp, Frequency(frequency))[1] <= durable_end
    ]
    if durable_bars and durable_end > bounded_start:
        runtime.durable_cache.write_all(
            spec.instrument_id,
            frequency,
            bounded_start,
            durable_end,
            durable_bars,
        )
        status = BackfillStatus.WRITTEN
        detail = None
    else:
        status = BackfillStatus.FETCHED_NOT_DURABLE
        detail = (
            "contract not provably final within BAR_COMPLETENESS_LAG; "
            "bars fetched but durable write skipped"
        )

    return ContractBackfillResult(
        instrument_id=spec.instrument_id,
        slug=spec.slug,
        bounded_start=bounded_start.isoformat(),
        bounded_end=bounded_end.isoformat(),
        trade_count=len(trades),
        bar_count=len(bars),
        total_volume=sum(float(bar.volume) for bar in bars),
        distinct_hl_bars=sum(1 for bar in bars if bar.high != bar.low),
        example_bar=example_bar(bars),
        status=status,
        detail=detail,
    )


async def backfill_catalog(
    *,
    selection: SpecSelection,
    frequency: str,
    runtime: BackfillRuntime,
    catalog_discovery: CatalogDiscovery,
    limit: int | None,
) -> CatalogBackfillResult:
    intraday_skips: list[Any] = []
    if catalog_discovery.discover_specs:
        discovery = PolymarketSpecDiscovery(
            client=runtime.client,
            storage_backend=catalog_discovery.storage_backend,
            config=SpecDiscoveryConfig(),
            seed_path=catalog_discovery.seed_path,
        )
        if catalog_discovery.rediscover is not None:
            invalidated = discovery.invalidate_intraday_backfill_range(
                IntradayBackfillRange(
                    underlying=selection.underlying,
                    duration_minutes=selection.duration_minutes,
                    start=selection.start,
                    end=selection.end,
                ),
                below_spec_count=catalog_discovery.rediscover.below_spec_count,
            )
            logger.info("rediscover_invalidated_dates", extra={"count": invalidated})
        # best_effort=False: this is a trusted, human-run backfill script with
        # real credentials whose whole purpose is to PERSIST the discovered specs
        # (and it reads them back via ``catalog.load_all()`` below — a
        # read-after-write). A silently-swallowed durable-store write would defeat
        # the script and hand back stale/empty data, so the write must fail loud.
        discovered = discovery.backfill_intraday_direction_specs(
            span=IntradayBackfillRange(
                underlying=selection.underlying,
                duration_minutes=selection.duration_minutes,
                start=selection.start,
                end=selection.end,
            ),
            best_effort=False,
            skipped=intraday_skips,
        )
        logger.info(
            "discovered_specs",
            extra={"count": len(discovered), "skipped_dates": len(intraday_skips)},
        )

    catalog = HistoricalSpecCatalog(storage_backend=get_storage_backend())
    matched = matching_specs(catalog.load_all(), selection)
    if limit is not None:
        matched = matched[:limit]

    registry = PredictionContractSpecRegistry(CatalogSpecLoader(matched))
    source = PolymarketBarSource(client=runtime.client, registry=registry)
    results: list[ContractBackfillResult] = []
    for index, spec in enumerate(matched, start=1):
        logger.info(
            "backfill_contract_start",
            extra={
                "index": index,
                "total": len(matched),
                "instrument_id": spec.instrument_id,
                "slug": spec.slug,
            },
        )
        results.append(
            await backfill_contract(
                spec=spec,
                frequency=frequency,
                source=source,
                runtime=runtime,
            )
        )

    failed_count = count_failed_or_raise(results)
    return CatalogBackfillResult(
        underlying=selection.underlying,
        duration_minutes=selection.duration_minutes,
        frequency=frequency,
        start=selection.start.isoformat(),
        end=selection.end.isoformat(),
        catalog_matches=len(matched),
        written=sum(1 for row in results if row.status == BackfillStatus.WRITTEN),
        skipped_covered=sum(1 for row in results if row.status == BackfillStatus.SKIPPED_COVERED),
        zero_bars=sum(1 for row in results if row.status == BackfillStatus.ZERO_BARS),
        fetched_not_durable=sum(
            1 for row in results if row.status == BackfillStatus.FETCHED_NOT_DURABLE
        ),
        outside_feed_horizon=sum(
            1 for row in results if row.status == BackfillStatus.OUTSIDE_FEED_HORIZON
        ),
        total_trades=sum(row.trade_count for row in results),
        total_bars=sum(row.bar_count for row in results),
        contracts=results,
        failed=failed_count,
        skipped_intraday_dates=[{"date": s.date, "reason": s.reason} for s in intraday_skips],
    )
