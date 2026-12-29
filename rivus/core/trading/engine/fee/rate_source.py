"""Where the simulated adapter reads a market's fee schedule from.

A live Polymarket fill books the same schedule: ``Fill.fees`` is the
sum of ``VenueFeeSchedule.fee`` over the fill's own executed legs, so a source
that cannot answer for an instrument is a refusal, never a zero.
``UnmeteredFeeRates`` is the one named "no source" declaration — a venue that
declares it cannot price anything, so it must refuse rather than book a zero;
``ensure_fee_schedules`` is the startup/registration preflight that turns every
unmetered instrument into ONE typed error instead of a mid-run fill that cannot
be priced.
"""

from __future__ import annotations

import logging
from decimal import Decimal
from typing import Iterable, Protocol, Tuple

from rivus.core.trading.engine.fee.errors import (
    FeeScheduleMissingError,
    FeeScheduleUnsupportedError,
)
from rivus.core.trading.engine.venue.fee_schedule import VenueFeeSchedule
from rivus.core.trading.live.constant import DECLINE_LOG_MAX_INSTRUMENTS

logger = logging.getLogger(__name__)

_ZERO = Decimal("0")


class FeeRateSource(Protocol):
    def schedule_for(self, instrument_id: str) -> VenueFeeSchedule:
        """The schedule to price ``instrument_id`` with; raises when none is on record."""
        ...


class FeeSchedulePreflightError(Exception):
    """One or more configured instruments have no tradeable fee schedule.

    ``unmetered`` holds every ``(instrument_id, reason)`` pair that failed, so
    the caller reports the whole list at once instead of discovering the next
    one on the next start (or, worse, on a venue fill).
    """

    def __init__(self, unmetered: Iterable[Tuple[str, str]]) -> None:
        self.unmetered: Tuple[Tuple[str, str], ...] = tuple(unmetered)
        detail = "; ".join(f"{instrument}: {reason}" for instrument, reason in self.unmetered)
        super().__init__(
            f"no tradeable Polymarket fee schedule for {len(self.unmetered)} instrument(s): "
            f"{detail}"
        )


class UnmeteredFeeRates:
    """The one named "no fee data" source: a venue that declares it cannot price.

    Declaring that here — instead of a default ``None`` or a zero rate — keeps the
    gap loud: construction logs CRITICAL and every ``schedule_for`` raises. A
    caller must therefore decline to REGISTER the instrument (no spec, no routing
    state) rather than book an invented zero; the live adapter's existing no-spec /
    unreconciled-holding decline then refuses every order for it, so no order
    ever reaches the venue. This is NOT a fallback: it is the explicit
    "cannot price this venue yet" arm, and it trades nothing.
    No production path constructs it.
    """

    def __init__(self) -> None:
        logger.critical(
            "polymarket_live_fee_rates_unmetered",
            extra={
                "detail": (
                    "this venue declares no fee-rate source; no order may be placed "
                    "until a Gamma fee schedule is resolvable"
                )
            },
        )

    def schedule_for(self, instrument_id: str) -> VenueFeeSchedule:
        raise FeeScheduleMissingError(
            f"instrument {instrument_id} has no fee-rate source: this venue is "
            "declared unmetered and there is no fallback rate"
        )


class BoundedLogOnce:
    """Log the first occurrence per instrument, bounded like the decline throttle.

    Registration is retried on every event while an instrument is DEFERRED, so an
    unbounded ``set`` of already-logged instruments would grow with the rolling
    universe. This keeps the adapter's bounded-table discipline
    (``DECLINE_LOG_MAX_INSTRUMENTS``, ``DeclineLogThrottle``): past the cap the
    oldest entry is evicted, so a long-running engine cannot grow it without
    bound while a persistent reason still logs once per instrument.
    """

    def __init__(self, max_instruments: int = DECLINE_LOG_MAX_INSTRUMENTS) -> None:
        self._max_instruments = max_instruments
        self._seen: dict[str, None] = {}

    def first_time(self, instrument_id: str) -> bool:
        """True the first time ``instrument_id`` is seen (and evict past the cap)."""
        if instrument_id in self._seen:
            return False
        if len(self._seen) >= self._max_instruments:
            del self._seen[next(iter(self._seen))]
        self._seen[instrument_id] = None
        return True


def _unmetered_fee_schedules(
    fee_rates: FeeRateSource, instrument_ids: Iterable[str]
) -> list[tuple[str, str]]:
    unmetered: list[tuple[str, str]] = []
    for instrument_id in instrument_ids:
        try:
            schedule = fee_rates.schedule_for(instrument_id)
        except (FeeScheduleMissingError, FeeScheduleUnsupportedError) as exc:
            unmetered.append((instrument_id, str(exc)))
            continue
        if schedule.rate > _ZERO and not schedule.taker_only:
            unmetered.append(
                (
                    instrument_id,
                    f"schedule {schedule.condition_id} ({schedule.fee_type}) is not "
                    "taker_only; its maker fee cannot be priced",
                )
            )
    return unmetered


def ensure_fee_schedules(fee_rates: FeeRateSource, instrument_ids: Iterable[str]) -> None:
    """Refuse to trade any instrument whose venue fee cannot be priced.

    Resolves ``fee_rates.schedule_for`` for every instrument and raises ONE
    :class:`FeeSchedulePreflightError` naming each ``(instrument, reason)`` the
    source refused, plus any schedule that charges makers (a non-``taker_only``
    schedule with a non-zero rate). A zero-rate schedule is tradeable at zero even
    when it is not ``taker_only``: ``VenueFeeSchedule.fee`` returns 0 for it
    before it ever asks about the role.

    The capture-host check is NOT performed here: it belongs to the source
    (``CatalogFeeRateSource.schedule_for``), which raises
    ``FeeScheduleUnsupportedError`` and is therefore reported through this same
    typed error.

    Call this BEFORE an engine can trade (startup, and again for an instrument
    registered mid-run): a ``FeeScheduleMissingError`` raised at fill time would
    halt the instrument only after the venue fill.
    """
    unmetered = _unmetered_fee_schedules(fee_rates, instrument_ids)
    if unmetered:
        raise FeeSchedulePreflightError(unmetered)


def is_priced(fee_rates: FeeRateSource, instrument_id: str) -> bool:
    """True when ``instrument_id`` passes the same preflight the engine applies before trading."""
    return not _unmetered_fee_schedules(fee_rates, (instrument_id,))
