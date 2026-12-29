"""Errors of ``rivus.core.prediction_markets.data``."""

from __future__ import annotations


class DataApiInvalidPayloadError(ValueError):
    """Malformed venue payload (a data failure, not a caller bug)."""


class DataApiRetriesExhaustedError(RuntimeError):
    """Raised by the venue data client's page loop when every bounded attempt failed transiently.

    A ``RuntimeError`` subclass so existing ``except RuntimeError`` callers are unchanged; a
    caller that wants to degrade ONE request (a per-game tape) catches exactly this type.
    """


class EmptyWindowError(ValueError):
    """The requested window, bounded to the contract's [market_start, expiry), is empty.

    Per-contract data absence (the contract has no life inside the window), not a
    malformed call.
    """


class LowerCaseConditionIdRefusedError(ValueError):
    """A ValueError subclass, so callers catching ValueError are unaffected."""


class MidpointUnavailableError(RuntimeError):
    """The CLOB did not give a usable midpoint answer (transport, status, JSON or payload shape).

    The probe's caller treats it as "cannot tell", never as a verdict.
    """
