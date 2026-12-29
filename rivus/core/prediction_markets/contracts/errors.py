"""Errors of ``rivus.core.prediction_markets.contracts``."""

from __future__ import annotations

from typing import ClassVar

from rivus.core.market_data.errors.code import CodedError


class ResolutionLegPayoutTypeError(ValueError):
    """A ``ResolutionLeg`` was built with a payout that is not a ``Decimal``."""


class ResolutionTokenMismatchError(CodedError, ValueError):
    """``VenueResolution.paid_out`` was asked about a token that is on neither leg."""

    code: ClassVar[str] = "ResolutionTokenMismatch"
