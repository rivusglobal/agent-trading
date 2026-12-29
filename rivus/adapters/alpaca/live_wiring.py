"""Alpaca's live engine wiring (paper or live account): the owner's adapter, its gates and how
its orders rest. Installed for the ``ALPACA_EQUITY`` path by ``rivus.entry.compose``."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final, Optional

from rivus.adapters.alpaca.constant import ALPACA_FILL_READ_SECONDS
from rivus.core.contracts.config_user_id import resolve_config_user_id
from rivus.core.contracts.venue.descriptor import require_venue_descriptors
from rivus.core.trading.engine.execution.live_adapter import LiveAdapterPolicy
from rivus.core.trading.engine.orders.admission import AllAdmissionGates
from rivus.core.trading.engine.venue.registry import VenueCapability
from rivus.core.trading.realtime.runtime_components import (
    EngineWiring,
    LiveVenueSettings,
    RealtimeRuntimeComponents,
    account_equity_gate,
)

if TYPE_CHECKING:
    from rivus.core.infra.config.rivus_config import RivusConfig
    from rivus.core.trading.live.io import StateStore
    from rivus.core.trading.realtime.live_recorder import LiveRecorder
    from rivus.core.trading.realtime.live_runner import LiveRunner

# Alpaca accepts equity orders during closed market hours (queued for the next regular session
# open) and reports an aggregate fill once the order is final. Orders are sent as the strategy
# specifies (no market-to-limit rewrite or collar), submitted on the decision step so closed-market
# orders rest before the next open, and kept resting across ``fill_timeout_seconds`` rather than
# cancelled after 5 s. In-flight orders stay persisted: Alpaca finds an order by our client id, so
# a restart adopts each one, and the book seeded from the account decides once whether its
# aggregate fill is already held, so it is never booked twice.
ALPACA_LIVE_ADAPTER_POLICY: Final[LiveAdapterPolicy] = LiveAdapterPolicy(
    cancel_unfilled_limit_at_timeout=False,
    market_entry_as_limit_at_mark=False,
    rest_unfilled_market_at_timeout=True,
    submit_orders_on_decision_step=True,
)


def alpaca_components(
    config: RivusConfig,
    runner: LiveRunner,
    recorder: Optional[LiveRecorder],
    state_manager: StateStore,
) -> RealtimeRuntimeComponents:
    """Live components for an engine whose ``exchange`` is ``alpaca_paper`` or ``alpaca``."""
    owner = resolve_config_user_id(config)
    if not owner:
        raise ValueError(f"{config.exchange} live execution requires config.user_id")
    venue_id = require_venue_descriptors().declarable_venue(config.exchange)
    adapter = runner.venues.named(
        config.exchange, VenueCapability.OWNER_ACCOUNT_EXECUTION
    ).owner_account_execution(
        user_id=owner,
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
            order_poll_interval_seconds=ALPACA_FILL_READ_SECONDS,
            whole_share_only=True,
            order_admission=AllAdmissionGates(
                (adapter.order_admission, account_equity_gate(config, venue_id, adapter))
            ),
            policy=ALPACA_LIVE_ADAPTER_POLICY,
        ),
    )
