"""Robinhood's live and confirm engine wiring: its execution path, exchange label and builders."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Final, Optional

from rivus.adapters.robinhood.descriptor import ROBINHOOD_CONFIRM_SPEC, ROBINHOOD_EQUITY_EXCHANGE
from rivus.core.contracts.config_user_id import resolve_config_user_id
from rivus.core.infra.process.deployed_env import require_deployed_env_for
from rivus.core.trading.engine.confirm.errors import ConfirmLaunchRefusedError
from rivus.core.trading.engine.execution.live_adapter import LiveAdapterPolicy
from rivus.core.trading.engine.venue.registry import VenueCapability
from rivus.core.trading.live.confirm_no_send_adapter import ConfirmNoSendAdapter
from rivus.core.trading.live.io import StateStore, require_live_io
from rivus.core.trading.realtime.live_state_dir import live_state_dir
from rivus.core.trading.realtime.runtime_components import (
    EngineWiring,
    LiveVenueSettings,
    RealtimeRuntimeComponents,
)

if TYPE_CHECKING:
    from rivus.core.infra.config.rivus_config import RivusConfig
    from rivus.core.trading.engine.trading_engine import TradingEngine
    from rivus.core.trading.realtime.live_recorder import LiveRecorder
    from rivus.core.trading.realtime.live_runner import LiveRunner

logger = logging.getLogger(__name__)

# Robinhood's fill/status polls are agent-facing MCP HTTP round trips (one
# ``get_equity_orders`` listing per poll), so 10/s would be abusive. Used both
# as this venue's ``LiveAdapter`` poll cadence and as the wait before the single
# bounded re-read that reconciles an ambiguous submission.
ROBINHOOD_SUBMIT_POLL_INTERVAL_SECONDS: Final[float] = 0.5

# How the engine books and rests Robinhood orders.
VENUE_LIVE_ADAPTER_POLICY: Final[LiveAdapterPolicy] = LiveAdapterPolicy(
    # Closed-market / passive limits rest at the broker instead of cancelling at 5 s.
    cancel_unfilled_limit_at_timeout=False,
    # Preserve the Trade fields the direct adapter booked (requested price,
    # fill proportion, zero slippage).
    populate_requested_trade_fields=True,
    # Submit the exact order type the strategy asks for (no market-to-limit rewrite or collar).
    market_entry_as_limit_at_mark=False,
    # Closed-market queued market orders rest at the broker instead of cancelling at 5 s.
    rest_unfilled_market_at_timeout=True,
    # Submit newly queued MARKET/LIMIT orders on the decision step so they rest before open.
    submit_orders_on_decision_step=True,
)


def _stamped_account_id(config: RivusConfig) -> str:
    """The account a launch-stamped live row declared; a stamp without one is corrupt."""
    if not config.execution_account_id or not config.execution_account_id.strip():
        raise ValueError(
            "a config carrying venue_declaration_policy must carry execution_account_id"
        )
    return config.execution_account_id.strip()


def robinhood_components(
    config: RivusConfig,
    runner: LiveRunner,
    recorder: Optional[LiveRecorder],
    state_manager: StateStore,
) -> RealtimeRuntimeComponents:
    """Live components for a Robinhood equity engine."""

    # The SAME single owner-id resolution the rest of this runtime uses
    # (e.g. TradeIntentRouting above) — never a second, independently
    # derived id. A refresh/order placed under the wrong owner's token
    # is unrecoverable, so this must be the one path config.user_id
    # reaches production through.
    robinhood_user_id = resolve_config_user_id(config)
    if not robinhood_user_id:
        raise ValueError(
            "ROBINHOOD_EQUITY live execution requires config.user_id or "
            "strategy_registry_user_id to be set"
        )
    # A launch-stamped row names the account it must trade; the
    # adapter refuses if the broker reports a different one. Both paths keep
    # the authorization gate inside ``from_env*`` (BEFORE any
    # credential read), so a live engine without a record never boots.
    robinhood_adapter = runner.venues.named(
        ROBINHOOD_EQUITY_EXCHANGE, VenueCapability.OWNER_ACCOUNT_EXECUTION
    ).owner_account_execution(
        user_id=robinhood_user_id,
        instrument_ids=list(config.instruments),
        declared_account_id=(
            None if config.venue_declaration_policy is None else _stamped_account_id(config)
        ),
    )
    return RealtimeRuntimeComponents.live(
        exchange_adapter=robinhood_adapter,
        wiring=EngineWiring(
            state_manager=state_manager,
            recorder=recorder,
            startup_reconciler=robinhood_adapter.reconcile_at_startup,
        ),
        venue=LiveVenueSettings(
            fill_timeout_seconds=config.fill_timeout_seconds,
            whole_share_only=True,
            order_admission=robinhood_adapter.order_admission,
            order_poll_interval_seconds=ROBINHOOD_SUBMIT_POLL_INTERVAL_SECONDS,
            policy=VENUE_LIVE_ADAPTER_POLICY,
        ),
    )


def _robinhood_confirm_startup(engine: TradingEngine) -> None:
    logger.warning("robinhood_confirm_engine_holdings_not_seeded")


def robinhood_confirm_components(
    config: RivusConfig, recorder: Optional[LiveRecorder]
) -> RealtimeRuntimeComponents:
    """The stack of a Robinhood confirm engine, built WITHOUT ``robinhood_components``.

    That builder would load the owner's Robinhood token and hand the engine process a
    credentialed order path. This one builds ``ConfirmNoSendAdapter``: no client, no
    token, no send, no reads (so the engine's holdings are not seeded and it says so at start).
    The account is the one the parent-side launch declaration read from the broker and stamped
    (``apply_venue_declaration``); a row without that stamp has no account and is refused."""
    require_deployed_env_for(f"{config.exchange} confirm engine")
    if config.venue_declaration_policy is None:
        raise ConfirmLaunchRefusedError(
            "a Robinhood confirm engine needs the launch's venue declaration (its account)"
        )
    no_send_adapter = ConfirmNoSendAdapter(
        spec=ROBINHOOD_CONFIRM_SPEC,
        account_id=_stamped_account_id(config),
    )
    return RealtimeRuntimeComponents.live(
        exchange_adapter=no_send_adapter,
        wiring=EngineWiring(
            state_manager=require_live_io().open_state_store(live_state_dir(config.strategy_name)),
            recorder=recorder,
            startup_reconciler=_robinhood_confirm_startup,
        ),
        venue=LiveVenueSettings(
            fill_timeout_seconds=config.fill_timeout_seconds,
            whole_share_only=True,
            order_admission=no_send_adapter,
            order_poll_interval_seconds=ROBINHOOD_SUBMIT_POLL_INTERVAL_SECONDS,
            policy=VENUE_LIVE_ADAPTER_POLICY,
        ),
    )
