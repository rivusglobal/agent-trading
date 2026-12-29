"""Small value types and enums of ``rivus.core.trading.engine.reconcile``."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from enum import StrEnum
from typing import Optional

from rivus.core.trading.engine.orders.unreconciled import UnreconciledOrder
from rivus.core.trading.live.execution_engine import RecoveredVenueOrder


class ReconcileVerdict(StrEnum):
    """The outcome of one venue read in ``LiveAdapter.reconcile``.

    * ``AGREES``: the venue has no order under the ambiguous client id. Clears the
      order only after enough counted repeats.
    * ``FOUND``: the venue lists an order under that client id. It is adopted.
    * ``NO_EVIDENCE``: a failed or unparseable read. Backs the order off.
    """

    AGREES = "agrees"
    FOUND = "found"
    NO_EVIDENCE = "no_evidence"


@dataclass(frozen=True)
class ReconcileFinding:
    """``order`` is the snapshot the read was planned from: the finding applies
    only if the adapter still holds exactly that snapshot (same role,
    ``marked_at``, confirmations and next read), since the clock thread or
    another pass may have changed it while the read ran outside the lock.
    ``read_at`` (monotonic) is stamped BEFORE the venue was asked; the order's
    age test uses it. ``venue_filled_quantity`` (zero) and ``basis_status``
    (``"absent"``) describe an ``AGREES``, ``found`` the order of a ``FOUND``; each is
    ``None`` otherwise.
    """

    instrument_id: str
    order: UnreconciledOrder
    read_at: float
    verdict: ReconcileVerdict
    venue_filled_quantity: Optional[Decimal]
    basis_status: Optional[str]
    found: Optional[RecoveredVenueOrder]
