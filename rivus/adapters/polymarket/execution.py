"""Polymarket's live execution path: its id, the rule that claims a config, and its builder."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Final, Optional

from rivus.adapters.polymarket.instrument_prefix import POLYMARKET_PREFIX
from rivus.core.contracts.venue.descriptor import require_venue_descriptors
from rivus.core.contracts.venue.live_execution_venue import LiveExecutionVenue
from rivus.core.prediction_markets.instrument_convention import (
    is_family_instrument,
    is_refused_instrument,
)

if TYPE_CHECKING:
    from rivus.core.infra.config.rivus_config import RivusConfig
    from rivus.core.trading.live.io import StateStore
    from rivus.core.trading.realtime.live_recorder import LiveRecorder
    from rivus.core.trading.realtime.live_runner import LiveRunner
    from rivus.core.trading.realtime.runtime_components import RealtimeRuntimeComponents

# PolymarketExchangeAdapter behind the shared LiveAdapter stack, over
# PolymarketClobClient.
# The sole Polymarket live-execution path, NBA included.
POLYMARKET_DIRECT: Final[LiveExecutionVenue] = LiveExecutionVenue("polymarket_direct")


class EngineChildEntryRequiredError(RuntimeError):
    """A Polymarket live engine started in a process that wired no order-placing builder."""


def resolve_polymarket_execution_path(
    *, exchange: str, instruments: Sequence[str], declares_prediction_universe: bool
) -> LiveExecutionVenue | None:
    """Both Polymarket shapes answer ``POLYMARKET_DIRECT``: a declared prediction universe
    (an ``nba`` one included) or a Polymarket-family instrument id, built by the SAME branch.

    The venue label alone never selects the international adapter. A Polymarket-family id must
    be present, and a ``polymarket_us:`` id never is one: that venue claims its own ``exchange``
    label (``resolve_polymarket_us_execution_path``). A universe-only config is Polymarket
    whatever its label says. Sport-specific prefixes (``polymarket_nba:`` and friends) name a BAR
    SOURCE, not an execution path, and are matched by no branch here.
    """
    polymarket_family = declares_prediction_universe or any(
        is_family_instrument(instrument_id) for instrument_id in instruments
    )
    if (
        exchange == require_venue_descriptors().family_exchange()
        and polymarket_family
        and not any(is_refused_instrument(instrument_id) for instrument_id in instruments)
    ):
        return POLYMARKET_DIRECT
    if declares_prediction_universe and not instruments:
        return POLYMARKET_DIRECT
    if any(instrument_id.startswith(POLYMARKET_PREFIX) for instrument_id in instruments):
        return POLYMARKET_DIRECT
    return None


def polymarket_components(
    config: RivusConfig,
    runner: LiveRunner,
    recorder: Optional[LiveRecorder],
    state_manager: StateStore,
) -> RealtimeRuntimeComponents:
    """Live components for the one Polymarket direct execution path, from the launcher."""
    if runner._live_components is None:
        raise EngineChildEntryRequiredError(
            "a Polymarket direct live engine needs RunWiring.live_components, which only the "
            "engine child entry (bounded_engine_child_main) wires"
        )
    return runner._live_components(config, runner, recorder, state_manager)
