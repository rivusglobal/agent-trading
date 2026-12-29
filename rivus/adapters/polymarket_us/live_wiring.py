"""Polymarket US live engine wiring: the owner's adapter behind its authorization and caps."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from rivus.adapters.polymarket_us.descriptor import POLYMARKET_US_VENUE_ID
from rivus.adapters.polymarket_us.trading.exchange_adapter import (
    POLYMARKET_US_LIVE_ADAPTER_POLICY,
)
from rivus.core.contracts.config_user_id import resolve_config_user_id
from rivus.core.trading.engine.orders.admission import AllAdmissionGates
from rivus.core.trading.engine.venue.registry import VenueCapability
from rivus.core.trading.live.io import StateStore
from rivus.core.trading.realtime.runtime_components import (
    EngineWiring,
    LiveVenueSettings,
    RealtimeRuntimeComponents,
    account_equity_gate,
)

if TYPE_CHECKING:
    from rivus.core.infra.config.rivus_config import RivusConfig
    from rivus.core.trading.realtime.live_recorder import LiveRecorder
    from rivus.core.trading.realtime.live_runner import LiveRunner


def polymarket_us_components(
    config: RivusConfig,
    runner: LiveRunner,
    recorder: Optional[LiveRecorder],
    state_manager: StateStore,
) -> RealtimeRuntimeComponents:
    """Live components for a Polymarket US engine on its owner's connected key.

    Building the adapter reads the owner's trading authorization before any key, so an owner who
    never enabled live trading (with caps) cannot boot one. Every new-risk order then passes the
    owner's caps and the account-equity ceiling.
    """
    user_id = resolve_config_user_id(config)
    if not user_id:
        raise ValueError("a Polymarket US live engine requires config.user_id")
    if config.venue_declaration_policy is None or not config.execution_account_id:
        raise ValueError("a Polymarket US live engine needs the key its launch declared")
    adapter = runner.venues.named(
        POLYMARKET_US_VENUE_ID, VenueCapability.OWNER_ACCOUNT_EXECUTION
    ).owner_account_execution(
        user_id=user_id,
        instrument_ids=list(config.instruments),
        declared_account_id=config.execution_account_id,
    )
    return RealtimeRuntimeComponents.live(
        exchange_adapter=adapter,
        wiring=EngineWiring(
            state_manager=state_manager,
            recorder=recorder,
            startup_reconciler=adapter.reconcile_at_startup,
        ),
        venue=LiveVenueSettings(
            fill_timeout_seconds=config.fill_timeout_seconds,
            order_admission=AllAdmissionGates(
                (
                    adapter.order_admission,
                    account_equity_gate(config, POLYMARKET_US_VENUE_ID, adapter),
                )
            ),
            policy=POLYMARKET_US_LIVE_ADAPTER_POLICY,
        ),
    )
