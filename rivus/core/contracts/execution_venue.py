"""Which execution adapter a live engine builds — one selector, two readers.

``RealtimeRuntimeComponents`` picks the adapter that places a live engine's
orders. The worker parent needs the SAME answer before it launches the engine,
to scope broker-only controls to the venue that actually receives orders. Two
independent derivations of "which venue is the broker" is a correctness hazard
rather than a duplication nit: the parent's copy guards controls whose failure
is silent, with every health signal green.

Deliberately keyed on ``exchange`` + ``instruments`` and NOT on ``mode``. The
broker venue is a property of the strategy and cannot change between its paper
rehearsal and its live promotion, so the parent can resolve it for a paper engine
too, which is the whole point of the rehearsal.
A config no venue claims takes the exchange path.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

from rivus.core.contracts.exchange import valid_exchanges
from rivus.core.contracts.venue.descriptor import require_venue_descriptors
from rivus.core.contracts.venue.live_execution_venue import EXCHANGE_ADAPTER, LiveExecutionVenue
from rivus.core.infra.config.value_text import closed_set_text

# A stored config that names the removed SnapTrade venue, as ``exchange`` or as a
# ``selected_execution_venue`` stamp, is refused with this message, never re-routed.
REMOVED_SNAPTRADE_VENUE: Final[str] = "snaptrade"
REMOVED_SNAPTRADE_VENUE_MESSAGE: Final[str] = (
    f"venue '{REMOVED_SNAPTRADE_VENUE}' was removed (owner decision 2026-11-23): SnapTrade no "
    "longer routes live orders; relaunch the engine on another venue"
)


def resolve_live_execution_venue(
    *, exchange: str, instruments: Sequence[str], declares_prediction_universe: bool = False
) -> LiveExecutionVenue:
    """Return the execution path a live engine with this config will build.

    The first registered venue whose resolver claims the config wins (registry order); a config
    nobody claims takes the exchange path. A resolver keyed on an ``exchange`` value no other
    config carries cannot change what an existing config resolves to.
    """
    for descriptor in require_venue_descriptors().descriptors:
        if descriptor.execution_resolver is None:
            continue
        venue = descriptor.execution_resolver(
            exchange=exchange,
            instruments=instruments,
            declares_prediction_universe=declares_prediction_universe,
        )
        if venue is not None:
            return venue
    return EXCHANGE_ADAPTER


def stamp_consistency_error(
    *,
    exchange: str,
    instruments: Sequence[str],
    selected_execution_venue: str | None,
    declares_prediction_universe: bool = False,
) -> str | None:
    """Why a persisted ``selected_execution_venue`` contradicts
    the rest of the config, or ``None``.
    The one rule, shared by runtime resolution and ``RivusConfig.validate``: a stamp must name a
    live execution venue and agree with what ``exchange`` and ``instruments`` resolve to.
    """
    if REMOVED_SNAPTRADE_VENUE in (exchange, selected_execution_venue):
        return REMOVED_SNAPTRADE_VENUE_MESSAGE
    if selected_execution_venue is None:
        return None
    known = sorted(require_venue_descriptors().live_execution_venues())
    if selected_execution_venue not in known:
        return (
            f"selected_execution_venue must be one of {known} or unset, got "
            f"{closed_set_text(selected_execution_venue, known)}"
        )
    stamped = LiveExecutionVenue(selected_execution_venue)
    resolved = resolve_live_execution_venue(
        exchange=exchange,
        instruments=instruments,
        declares_prediction_universe=declares_prediction_universe,
    )
    if resolved != stamped:
        return (
            f"selected_execution_venue {closed_set_text(selected_execution_venue, known)} "
            "contradicts "
            f"exchange {closed_set_text(exchange, valid_exchanges())} (which resolves to "
            f"{resolved!r})"
        )
    return None


def resolve_config_execution_venue(
    *,
    exchange: str,
    instruments: Sequence[str],
    selected_execution_venue: str | None,
    declares_prediction_universe: bool = False,
) -> LiveExecutionVenue:
    """The venue a persisted engine config builds: the launch-time stamp first.

    ``selected_execution_venue`` is written only by the launch-time declaration
    (``rivus.application.trading.engines.venue.declaration``) and persisted on the engine record,
    so a
    restart reads the same answer and never re-selects. A stamp that is not a
    :class:`LiveExecutionVenue` or contradicts ``exchange`` is a corrupt record and
    raises. :func:`resolve_live_execution_venue` stays a pure function of
    ``(exchange, instruments)``.
    """
    error = stamp_consistency_error(
        exchange=exchange,
        instruments=instruments,
        selected_execution_venue=selected_execution_venue,
        declares_prediction_universe=declares_prediction_universe,
    )
    if error is not None:
        raise ValueError(error)
    if selected_execution_venue is None:
        return resolve_live_execution_venue(
            exchange=exchange,
            instruments=instruments,
            declares_prediction_universe=declares_prediction_universe,
        )
    return LiveExecutionVenue(selected_execution_venue)
