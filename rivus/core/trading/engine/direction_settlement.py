"""An expired prediction contract settles at the venue's own payout.

Pure resolver: no I/O, no engine imports. The venue's reported resolution is the SOLE settlement
authority; computed proxy oracles (reference-window comparison, converged own feed) are not used
because they disagree with it.
"""

from __future__ import annotations

from decimal import Decimal

from rivus.core.contracts.venue.descriptor import require_venue_descriptors
from rivus.core.prediction_markets.contracts.prediction_contract_spec import PredictionContractSpec
from rivus.core.prediction_markets.contracts.types import PredictionContractSubtype
from rivus.core.prediction_markets.contracts.venue_resolution import VenueResolution


class DirectionSettlementUnavailableError(RuntimeError):
    """No venue resolution has been ingested for an expired contract we must settle.

    Raised rather than settled at the current mark. The mark is a second estimate
    of the same fact, and a settlement has exactly one named authority; a run that
    silently blended venue payouts with mark closes would be non-comparable with itself.

    Realtime is deliberately NOT a caller: a contract that expired seconds ago has
    no venue resolution yet (Gamma posts ~1min after expiry), so the paper/live
    sweep leaves the position open and retries. Only a terminal backtest sweep,
    where "not yet" cannot become "yes", raises.
    """

    def __init__(self, spec: PredictionContractSpec) -> None:
        super().__init__(
            f"No ingested venue resolution for expired contract "
            f"{spec.instrument_id!r} (venue={spec.venue!r}, "
            f"condition_id={spec.condition_id!r}, expiry={spec.expiry.isoformat()}). "
            "Refusing to settle it at the current mark: that would be a second, "
            "unnamed settlement authority. Ingest the window first "
            "with scripts/backfill_venue_resolutions.py, which exits 0 only when "
            "every contract in the window is covered."
        )


def is_direction_contract(spec: PredictionContractSpec) -> bool:
    """A price-direction contract: the expiry-gated, must-resolve family."""
    return (
        spec.contract_subtype == PredictionContractSubtype.DIRECTION
        and spec.duration_minutes is not None
    )


def is_venue_settled_event_contract(spec: PredictionContractSpec) -> bool:
    """A generic event market of a venue whose descriptor says it settles at its venue payout:
    settles at that payout when one is stored, whatever its date, else at the mark. Other
    non-direction subtypes (threshold_above, ath, ...) keep the mark close."""
    return (
        require_venue_descriptors().settles_generic_events_at_payout(spec.venue)
        and spec.contract_subtype == PredictionContractSubtype.GENERIC_EVENT
    )


def settlement_close_price(spec: PredictionContractSpec, resolution: VenueResolution) -> Decimal:
    """The engine's settlement close price for ``spec`` under ``resolution``.

    ALWAYS the YES token's payout, never the held token's. The engine prices the instrument off
    the YES series and computes ``quantity * (price - entry_price)``; a negative quantity means
    holding the NO token (no native short), so the sign already expresses the inversion and
    ``resolution.paid_out(held_token)`` would apply it twice. Example (pinned by
    ``test_short_direction_position_resolving_down_profits``): short 10 @ 0.60, resolves DOWN:
    YES pays 0, P&L ``-10 * (0 - 0.60) = +6.00``.
    The tennis and scanner paper adapters correctly use ``paid_out(held_token)``: they report which
    side of the bet won, not a YES-series price.
    """
    return resolution.paid_out(spec.yes_token_id)
