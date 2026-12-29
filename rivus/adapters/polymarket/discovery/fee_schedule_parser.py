"""Gamma market row -> ``VenueFeeSchedule``."""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import Mapping, cast

from rivus.core.trading.engine.venue.fee_schedule import VenueFeeSchedule


class PolymarketFeeScheduleInvalidError(ValueError):
    """A Gamma ``feesEnabled`` / ``feeSchedule`` field is not the type the parser reads.

    A vendor data failure, not a caller bug. It stays a ``ValueError`` so the fee-capture loop
    that records one failed market by catching ``(KeyError, ValueError)`` sees the same class.
    """


_ZERO = Decimal("0")


def _decimal(condition_id: str, name: str, value: object) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise PolymarketFeeScheduleInvalidError(
            f"{condition_id}: feeSchedule.{name} must be a number, got {value!r}"
        )
    return Decimal(str(value))


def parse_gamma_fee_schedule(
    raw: Mapping[str, object],
    captured_at: datetime,
    source_host: str,
) -> VenueFeeSchedule:
    """Read ``feesEnabled`` / ``feeType`` / ``feeSchedule`` of one raw Gamma market.

    ``feesEnabled`` and ``feeType`` must be present (a missing key is a Gamma shape
    change). Live Gamma omits ``feeSchedule`` (or sends null) for a fees-disabled
    market, so there it is optional but ``feeType`` must be null; an enabled market
    must carry a schedule. ``exponent`` must be an integer and ``takerOnly`` a bool.
    """
    fees_enabled = raw["feesEnabled"]
    fee_type = cast("str | None", raw["feeType"])
    condition_id = str(raw["conditionId"]).lower()
    if not isinstance(fees_enabled, bool):
        raise PolymarketFeeScheduleInvalidError(
            f"{condition_id}: feesEnabled must be a bool, got {fees_enabled!r}"
        )
    if not fees_enabled:
        if fee_type is not None or raw.get("feeSchedule") is not None:
            raise ValueError(f"{condition_id}: feesEnabled is false but feeType/feeSchedule is set")
        return VenueFeeSchedule(
            condition_id=condition_id,
            captured_at=captured_at,
            source_host=source_host,
            fee_type=None,
            fees_enabled=False,
            rate=_ZERO,
            exponent=1,
            taker_only=True,
            rebate_rate=_ZERO,
        )
    schedule = cast("Mapping[str, object] | None", raw["feeSchedule"])
    if schedule is None:
        raise ValueError(f"{condition_id}: feesEnabled is true but feeSchedule is null")
    exponent = schedule["exponent"]
    if isinstance(exponent, bool) or not isinstance(exponent, int):
        raise PolymarketFeeScheduleInvalidError(
            f"{condition_id}: feeSchedule.exponent must be an integer, got {exponent!r}"
        )
    taker_only = schedule["takerOnly"]
    if not isinstance(taker_only, bool):
        raise PolymarketFeeScheduleInvalidError(
            f"{condition_id}: feeSchedule.takerOnly must be a bool, got {taker_only!r}"
        )
    return VenueFeeSchedule(
        condition_id=condition_id,
        captured_at=captured_at,
        source_host=source_host,
        fee_type=fee_type,
        fees_enabled=True,
        rate=_decimal(condition_id, "rate", schedule["rate"]),
        exponent=exponent,
        taker_only=taker_only,
        rebate_rate=_decimal(condition_id, "rebateRate", schedule["rebateRate"]),
    )
