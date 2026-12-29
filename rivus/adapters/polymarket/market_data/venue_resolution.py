"""The one named boundary adapter that turns a raw Gamma market row into a
:class:`~rivus.core.prediction_markets.contracts.venue_resolution.VenueResolution`.

This module is the only place in production code where a payout vector, a JSON
string, a list, or a positional index into any of them may appear.
The vector arrives here and dies here; every consumer downstream
sees named legs and asks ``paid_out(held_token_id)``.

Every refusal returns ``None`` and logs which check refused. Absence is reported,
never substituted; the named reason exists so an operator can
tell "the venue has not resolved this yet" apart from "the venue sent a shape we
refuse" without re-deriving it from the payload.
"""

from __future__ import annotations

import calendar
import json
import logging
import re
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from enum import StrEnum
from typing import Dict, List, Mapping, Optional, Tuple

from rivus.adapters.polymarket.descriptor import POLYMARKET_VENUE_ID
from rivus.adapters.polymarket.market_data.normalizer import _parse_clob_token_ids
from rivus.core.prediction_markets.contracts.types import (
    RESOLVED_PAYOUT_MIN,
    ResolutionLeg,
    ResolutionOutcome,
)
from rivus.core.prediction_markets.contracts.venue_resolution import VOID_PAYOUT, VenueResolution

logger = logging.getLogger(__name__)


class VenueResolutionAbsence(StrEnum):
    """Why :func:`parse_gamma_venue_resolution` refused to name a resolution.

    Reported to the operator log only. Nothing branches on it: every member means
    the same thing to a caller — there is no venue resolution for this contract
    right now — and a caller that treated one member as more settleable than
    another would be inventing an outcome the venue did not report.
    """

    MARKET_NOT_CLOSED = "market_not_closed"
    OUTCOME_PRICES_MISSING = "outcome_prices_missing"
    OUTCOME_PRICES_NOT_JSON = "outcome_prices_not_json"
    PAYOUT_VECTOR_NOT_TWO_LEGS = "payout_vector_not_two_legs"
    PAYOUT_NOT_NUMERIC = "payout_not_numeric"
    PAYOUT_NOT_FINITE = "payout_not_finite"
    PAYOUT_OUT_OF_RANGE = "payout_out_of_range"
    TOKEN_IDS_UNUSABLE = "token_ids_unusable"
    CONDITION_ID_MISSING = "condition_id_missing"
    CLOSED_TIME_MISSING = "closed_time_missing"
    CLOSED_TIME_UNPARSEABLE = "closed_time_unparseable"
    PAYOUT_VECTOR_NOT_DECIDABLE = "payout_vector_not_decidable"


def _absent(raw: Mapping[str, object], reason: VenueResolutionAbsence) -> Optional[VenueResolution]:
    """Log the named refusal and return the absence, so call sites read as one line."""
    extra: Dict[str, object] = {"reason": reason.value}
    condition_id = raw.get("conditionId")
    if condition_id is not None:
        # A malformed row may not carry one; log what is present rather than
        # inventing a placeholder that would then be searched for and not found.
        extra["condition_id"] = condition_id
    logger.info("venue_resolution_absent", extra=extra)
    return None


_GAMMA_TIMESTAMP_RE = re.compile(
    r"^(\d{4})-(\d{2})-(\d{2})[T t](\d{2}):(\d{2})(?::(\d{2})(?:\.(\d+))?)?"
    r"(Z|z|([+-])(\d{2})(?::?(\d{2})(?::?(\d{2}))?)?)$"
)


def _parse_gamma_timestamp(value: object) -> Optional[datetime]:
    """Parse Gamma's ``closedTime`` into an aware ``datetime``, or ``None``.

    Gamma sends ``"YYYY-MM-DD HH:MM:SS+00"`` — a space separator and a
    two-digit UTC offset — alongside standard ISO-8601 forms with ``T`` / ``Z``.
    """
    if not isinstance(value, str):
        return None
    match = _GAMMA_TIMESTAMP_RE.fullmatch(value.strip())
    if match is None:
        return None
    year, month, day = int(match.group(1)), int(match.group(2)), int(match.group(3))
    hour, minute = int(match.group(4)), int(match.group(5))
    second = int(match.group(6)) if match.group(6) is not None else 0
    frac = match.group(7)
    microsecond = int(frac[:6].ljust(6, "0")) if frac is not None else 0
    if not (
        1 <= year <= 9999
        and 1 <= month <= 12
        and 1 <= day <= calendar.monthrange(year, month)[1]
        and 0 <= hour <= 23
        and 0 <= minute <= 59
        and 0 <= second <= 59
    ):
        return None
    tz_token = match.group(8)
    if tz_token in ("Z", "z"):
        tzinfo = timezone.utc
    else:
        sign = -1 if match.group(9) == "-" else 1
        tz_h = int(match.group(10))
        tz_m = int(match.group(11)) if match.group(11) is not None else 0
        tz_s = int(match.group(12)) if match.group(12) is not None else 0
        if not (0 <= tz_h <= 23 and 0 <= tz_m <= 59 and 0 <= tz_s <= 59):
            return None
        tzinfo = timezone(sign * timedelta(hours=tz_h, minutes=tz_m, seconds=tz_s))
    return datetime(year, month, day, hour, minute, second, microsecond, tzinfo=tzinfo)


def _parse_payout_vector(
    outcome_prices_raw: object,
) -> Tuple[List[Decimal], Optional[VenueResolutionAbsence]]:
    """Parse Gamma ``outcomePrices`` into two payouts, or name the first refusal."""
    if outcome_prices_raw is None:
        return [], VenueResolutionAbsence.OUTCOME_PRICES_MISSING
    if isinstance(outcome_prices_raw, str):
        try:
            outcome_prices_raw = json.loads(outcome_prices_raw)
        except json.JSONDecodeError:
            return [], VenueResolutionAbsence.OUTCOME_PRICES_NOT_JSON
    if not isinstance(outcome_prices_raw, list) or len(outcome_prices_raw) != 2:
        return [], VenueResolutionAbsence.PAYOUT_VECTOR_NOT_TWO_LEGS

    payouts: List[Decimal] = []
    for price in outcome_prices_raw:
        try:
            payout = Decimal(str(price))
        except (InvalidOperation, ValueError, TypeError):
            return [], VenueResolutionAbsence.PAYOUT_NOT_NUMERIC
        if not payout.is_finite():
            # "NaN" and "Infinity" construct a valid Decimal from an untrusted
            # venue string and only raise on the first comparison. Reject here so
            # the refusal is named rather than an opaque InvalidOperation later.
            return [], VenueResolutionAbsence.PAYOUT_NOT_FINITE
        if not (Decimal("0") <= payout <= Decimal("1")):
            return [], VenueResolutionAbsence.PAYOUT_OUT_OF_RANGE
        payouts.append(payout)
    return payouts, None


def parse_gamma_venue_resolution(raw: Mapping[str, object]) -> Optional[VenueResolution]:
    """Read a closed Gamma market row into a ``VenueResolution``, or ``None``.

    Outcome = ``closed`` + ``outcomePrices`` (payout vector) matched to ``clobTokenIds`` by token
    identity, never the ``outcome`` string (tennis uses player names).

    The gate is ``closed``, NOT ``resolved``: Gamma no longer sends ``resolved``, and
    ``umaResolutionStatus`` is absent on older AMM markets.

    ``outcomePrices`` must have exactly two legs (``clobTokenIds`` is a pair, so a longer vector
    cannot be named). 0.5/0.5 is a void, which is a resolution. Any other non-decidable vector
    (both or neither paid, ``["0","0"]``, ``["0.6","0.4"]``) is absence, with no tolerance band.
    """
    if not raw.get("closed"):
        return _absent(raw, VenueResolutionAbsence.MARKET_NOT_CLOSED)

    condition_id = raw.get("conditionId")
    if not condition_id:
        return _absent(raw, VenueResolutionAbsence.CONDITION_ID_MISSING)

    closed_time_raw = raw.get("closedTime")
    if not closed_time_raw:
        return _absent(raw, VenueResolutionAbsence.CLOSED_TIME_MISSING)
    resolved_at = _parse_gamma_timestamp(closed_time_raw)
    if resolved_at is None:
        return _absent(raw, VenueResolutionAbsence.CLOSED_TIME_UNPARSEABLE)

    payouts, refusal = _parse_payout_vector(raw.get("outcomePrices"))
    if refusal is not None:
        return _absent(raw, refusal)

    token_pair = _parse_clob_token_ids(raw)
    if token_pair is None:
        return _absent(raw, VenueResolutionAbsence.TOKEN_IDS_UNUSABLE)

    paid_indices = [index for index, payout in enumerate(payouts) if payout >= RESOLVED_PAYOUT_MIN]
    if len(paid_indices) == 1:
        # The last positional index in the system: it is consumed here to name the
        # legs and never leaves this function.
        winner_index = paid_indices[0]
        loser_index = 1 - winner_index
        return VenueResolution(
            venue=POLYMARKET_VENUE_ID,
            condition_id=str(condition_id),
            resolved_at=resolved_at,
            outcome=ResolutionOutcome.DECIDED,
            winner=ResolutionLeg(token_id=token_pair[winner_index], payout=payouts[winner_index]),
            loser=ResolutionLeg(token_id=token_pair[loser_index], payout=payouts[loser_index]),
        )
    if payouts[0] == VOID_PAYOUT and payouts[1] == VOID_PAYOUT:
        return VenueResolution(
            venue=POLYMARKET_VENUE_ID,
            condition_id=str(condition_id),
            resolved_at=resolved_at,
            outcome=ResolutionOutcome.VOID,
            winner=ResolutionLeg(token_id=token_pair[0], payout=payouts[0]),
            loser=ResolutionLeg(token_id=token_pair[1], payout=payouts[1]),
        )
    return _absent(raw, VenueResolutionAbsence.PAYOUT_VECTOR_NOT_DECIDABLE)
