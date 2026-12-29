"""The per-market fee source of a ``VENUE_SCHEDULE`` backtest."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

from rivus.core.prediction_markets.discovery.assumed_fee_schedules import assumed_fee_schedules
from rivus.core.prediction_markets.discovery.catalog_fee_rate_source import (
    CatalogFeeRateSource,
    ensure_fee_rate_floor,
)
from rivus.core.prediction_markets.discovery.constant import GAMMA_API_HOST
from rivus.core.prediction_markets.discovery.venue_fee_schedule_store import VenueFeeScheduleStore

if TYPE_CHECKING:
    from rivus.core.infra.config.rivus_config import RivusConfig
    from rivus.core.infra.storage.base import StorageBackend
    from rivus.core.prediction_markets.contracts.prediction_contract_spec import (
        PredictionContractSpec,
    )
    from rivus.core.trading.engine.fee.rate_source import FeeRateSource


def venue_schedule_fee_source(
    config: RivusConfig,
    contract_specs: Mapping[str, PredictionContractSpec],
    artifact_backend: StorageBackend,
) -> FeeRateSource:
    """Read from ``artifact_backend`` -- in the sandbox child that is the scratch the parent
    staged (``materialize_fee_schedules``); with ``assumed_venue_fee_rate`` missing / fees-disabled
    rows are replaced by an in-memory assumed schedule. A traded market with no captured schedule
    raises ``FeeScheduleMissingError`` on its first fill; there is no fallback rate.
    """
    condition_by_instrument = {
        **{
            instrument_id: spec.condition_id.lower()
            for instrument_id, spec in contract_specs.items()
        },
        # Per-game NBA instruments are kept out of the spec catalog.
        **{
            row["instrument_id"]: row["condition_id"].lower()
            for row in config.resolved_nba_game_specs
        },
    }
    assumed = config.assumed_venue_fee_rate
    schedules = VenueFeeScheduleStore(artifact_backend).load_latest()
    if assumed is not None:
        # Per result dir (job id when the config carries it), else per strategy name.
        run = (config.backtest_results_subdir or config.strategy_name).rsplit("/", 1)[-1]
        schedules = assumed_fee_schedules(
            condition_by_instrument, assumed, run, config.backtest_start, schedules
        )
    source = CatalogFeeRateSource(
        condition_by_instrument=condition_by_instrument,
        schedules=schedules,
        expected_host=GAMMA_API_HOST,
    )
    if config.min_venue_fee_rate is not None:
        ensure_fee_rate_floor(source, config.min_venue_fee_rate)
    return source
