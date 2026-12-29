"""Fee source and per-game schedule capture for a paper engine under ``venue_schedule`` fees.

A paper fill books the market's own Polymarket Gamma schedule, exactly as the backtest and the
live venue path do. The source is the live path's
``RefreshableCatalogFeeRateSource``: static contracts are priced from the durable fee store at
build time, and each discovered market is priced from the Gamma row its data client already
resolved, through the same ``capture_priceable_fee_schedule`` live registration calls. Only the
sink differs: live persists and refreshes from the store, paper adds the schedule to the
snapshot in memory. A game whose row cannot yield a tradeable schedule stays DEFERRED and
``SimulatedFillSettings(decline_unpriced=True)`` declines its orders; there is no fallback rate and
nothing is priced at zero.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Mapping, cast

from rivus.adapters.polymarket.discovery.capture_priceable_fee_schedule import (
    capture_priceable_fee_schedule,
)
from rivus.core.market_data import paths as market_data_paths
from rivus.core.prediction_markets.discovery.catalog_fee_rate_source import (
    RefreshableCatalogFeeRateSource,
    durable_fee_rate_source,
)
from rivus.core.prediction_markets.discovery.constant import GAMMA_API_HOST
from rivus.core.trading.engine.fee.rate_source import BoundedLogOnce, is_priced
from rivus.core.trading.realtime.instrument_activation import InstrumentActivation
from rivus.core.trading.realtime.paper_venue_fees_hook import PaperVenueScheduleFees

if TYPE_CHECKING:
    from rivus.core.prediction_markets.contracts.prediction_contract_spec import (
        PredictionContractSpec,
    )
    from rivus.core.trading.realtime.live_runner import LiveRunner

logger = logging.getLogger(__name__)


def build_paper_venue_schedule_fees(runner: LiveRunner) -> PaperVenueScheduleFees:
    """Build the paper fee source over ``runner``'s static contracts and discovered games."""
    static_specs = cast(
        "Mapping[str, PredictionContractSpec]", dict(runner._resolved_contract_specs or {})
    )
    fee_rates = RefreshableCatalogFeeRateSource(
        durable_fee_rate_source(
            storage_backend=market_data_paths.get_storage_backend(),
            contract_specs=static_specs,
            instrument_conditions={},
            expected_host=GAMMA_API_HOST,
        )
    )
    refused_logged = BoundedLogOnce()
    no_capture_source_logged = BoundedLogOnce()

    def register(instrument_id: str) -> InstrumentActivation:
        if is_priced(fee_rates, instrument_id):
            return InstrumentActivation.ACTIVATED
        # Only a discovered market carries a retained Gamma row. Any other unpriced
        # instrument has no capture source: it stays DEFERRED and the adapter declines its
        # orders, never a zero rate.
        market = runner._data_client.discovered_market(instrument_id)
        if market is None:
            if no_capture_source_logged.first_time(instrument_id):
                logger.warning(
                    "paper_fee_schedule_no_capture_source",
                    extra={"instrument_id": instrument_id},
                )
            return InstrumentActivation.DEFERRED
        capture = capture_priceable_fee_schedule(market, expected_host=GAMMA_API_HOST)
        if capture.schedule is None:
            if refused_logged.first_time(instrument_id):
                logger.error(
                    "paper_fee_schedule_refused",
                    extra={
                        "instrument_id": instrument_id,
                        "reason": capture.reason,
                        "detail": capture.detail,
                    },
                )
            return InstrumentActivation.DEFERRED
        # Paper keeps the schedule in memory only; it never writes the durable fee store.
        fee_rates.add_captured(instrument_id, capture.schedule, expected_host=GAMMA_API_HOST)
        logger.info(
            "paper_fee_schedule_captured",
            extra={
                "instrument_id": instrument_id,
                "condition_id": capture.schedule.condition_id,
                "fee_type": capture.schedule.fee_type,
                "rate": str(capture.schedule.rate),
            },
        )
        return InstrumentActivation.ACTIVATED

    return PaperVenueScheduleFees(fee_rates=fee_rates, registration_hook=register)
