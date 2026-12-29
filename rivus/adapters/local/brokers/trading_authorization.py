"""Venue-keyed trading authorization: consent, pause and hard caps.

One record per (user, venue), stored in the OWNER's partition
(``backend_for_user(user_id)``), so a caller can only read or write its own
rows. Absence of a record means "never authorized" — never a default, and no
caller can authorize a user by omitting a field. Revoking keeps the record with
``revoked_at`` set: the owner's live engine still boots (a restart must keep
managing open positions) and its gate refuses every new-risk order, exactly as
when paused. Every write that depends on the record read before it is
conditional, so two concurrent enables or a resume racing a revoke cannot
silently overwrite each other.

1. **Enabled-without-caps is unrepresentable.** A record is constructed with
   ``TradingCaps``, whose fields are required, positive and finite. There is no
   constructor that produces an authorized record without them.
2. **Exits are never blocked.** ``evaluate_order`` returns ``None`` for any
   order that does not increase the position: pause, revocation and caps all
   govern new risk only. Blocking a protective exit is how a cap strands the
   position it was meant to bound.
3. **The check is a function, not a policy each venue re-derives.** A live
   adapter calls ``evaluate_order`` immediately before it submits (Robinhood's
   does today), so an engine launched
   by an MCP agent is bound exactly like one launched from the UI: the caps are
   read by owner id at order time, never passed in as a parameter.

Caps are in the class of limits that is kept: venue-mechanical, live-only, user-scoped, not
settable from strategy config, and absent from backtest and paper.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime
from decimal import Decimal, InvalidOperation
from enum import StrEnum
from typing import Callable

from rivus.adapters.local.brokers.trading_record_backend import TradingRecordBackend
from rivus.core.trading.brokers.constant import (
    TRADING_AUTHORIZATION_KEY_PREFIX,
    TRADING_AUTHORIZATION_PROVIDER,
)
from rivus.core.trading.brokers.errors import (
    BrokerDataError,
    TradingAuthorizationUnavailableError,
    TradingNotAuthorizedError,
)

_FIELD_VENUE = "venue"
_FIELD_CONSENT_VERSION = "consent_version"
_FIELD_AUTHORIZED_AT = "authorized_at"
_FIELD_PAUSED = "paused"
_FIELD_REVOKED_AT = "revoked_at"
_FIELD_CAPS = "caps"
_CAP_ORDER_NOTIONAL = "max_order_notional"
_CAP_POSITION_NOTIONAL = "max_position_notional"
_CAP_FIELDS = (_CAP_ORDER_NOTIONAL, _CAP_POSITION_NOTIONAL)


class TradingAuthorizationConflictError(Exception):
    """The record changed between the read and the write (or is already enabled); nothing was
    written."""


class TradingAuthorizationRefusal(StrEnum):
    """Why the order path refused this order. Every member sent nothing."""

    NOT_AUTHORIZED = "not_authorized"
    PAUSED = "paused"
    ORDER_NOTIONAL_EXCEEDED = "order_notional_exceeded"
    POSITION_NOTIONAL_EXCEEDED = "position_notional_exceeded"


@dataclass(frozen=True)
class TradingCaps:
    """The hard dollar limits an authorized account trades inside."""

    max_order_notional: Decimal
    max_position_notional: Decimal

    def __post_init__(self) -> None:
        for name in _CAP_FIELDS:
            value = getattr(self, name)
            if not isinstance(value, Decimal):
                raise TypeError(f"{name} must be a Decimal, got {type(value).__name__}")
            if not value.is_finite() or value <= 0:
                raise ValueError(f"{name} must be finite and > 0, got {value}")


@dataclass(frozen=True)
class TradingAuthorization:
    """One owner's permission to trade one venue, with its caps. ``revoked_at`` is ``None``
    while it stands; a revoked record admits no new risk but still boots the owner's engine."""

    user_id: str
    venue: str
    consent_version: str
    authorized_at: str
    paused: bool
    caps: TradingCaps
    revoked_at: str | None

    @property
    def active(self) -> bool:
        return self.revoked_at is None


def _row(authorization: TradingAuthorization) -> dict[str, object]:
    return {
        _FIELD_VENUE: authorization.venue,
        _FIELD_CONSENT_VERSION: authorization.consent_version,
        _FIELD_AUTHORIZED_AT: authorization.authorized_at,
        _FIELD_PAUSED: authorization.paused,
        _FIELD_REVOKED_AT: authorization.revoked_at,
        _FIELD_CAPS: {
            _CAP_ORDER_NOTIONAL: str(authorization.caps.max_order_notional),
            _CAP_POSITION_NOTIONAL: str(authorization.caps.max_position_notional),
        },
    }


def _require_row_stamp(name: str, value: object) -> None:
    if not isinstance(value, str):
        raise BrokerDataError(
            f"trading authorization row has a non-string {name}", TRADING_AUTHORIZATION_PROVIDER
        )
    try:
        datetime.fromisoformat(value)
    except ValueError as exc:
        raise BrokerDataError(
            f"trading authorization row has a non-ISO {name}: {exc}",
            TRADING_AUTHORIZATION_PROVIDER,
        ) from None


def _require_iso(name: str, value: str) -> None:
    try:
        datetime.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be ISO 8601, got {value!r}: {exc}") from None


def _parse_caps(raw: object) -> TradingCaps:
    if not isinstance(raw, dict):
        raise BrokerDataError(
            "trading authorization row has no caps object", TRADING_AUTHORIZATION_PROVIDER
        )
    missing = [name for name in _CAP_FIELDS if name not in raw]
    if missing:
        raise BrokerDataError(
            f"trading authorization row is missing caps {missing}", TRADING_AUTHORIZATION_PROVIDER
        )
    try:
        return TradingCaps(
            max_order_notional=Decimal(str(raw[_CAP_ORDER_NOTIONAL])),
            max_position_notional=Decimal(str(raw[_CAP_POSITION_NOTIONAL])),
        )
    except (InvalidOperation, TypeError, ValueError) as exc:
        raise BrokerDataError(
            f"trading authorization row has unusable caps: {exc}", TRADING_AUTHORIZATION_PROVIDER
        ) from None


class TradingAuthorizationStore:
    def __init__(
        self,
        backend_factory: Callable[[str], TradingRecordBackend | None],
    ) -> None:
        self._backend_factory = backend_factory

    def _backend(self, user_id: str) -> TradingRecordBackend:
        if not user_id:
            raise ValueError("user_id is required")
        backend = self._backend_factory(user_id)
        if backend is None:
            raise RuntimeError(
                "storage is not configured: cannot read or write trading authorizations"
            )
        return backend

    @staticmethod
    def _venue(venue: str) -> str:
        if not venue or "/" in venue:
            raise ValueError(f"invalid venue {venue!r}")
        return venue

    def _key(self, venue: str) -> str:
        return f"{TRADING_AUTHORIZATION_KEY_PREFIX}{self._venue(venue)}"

    def _record(self, user_id: str, venue: str, row: object) -> TradingAuthorization:
        if not isinstance(row, dict):
            raise BrokerDataError(
                "trading authorization row is not an object", TRADING_AUTHORIZATION_PROVIDER
            )
        try:
            stored_venue = row[_FIELD_VENUE]
            consent_version = row[_FIELD_CONSENT_VERSION]
            authorized_at = row[_FIELD_AUTHORIZED_AT]
            paused = row[_FIELD_PAUSED]
        except KeyError as exc:
            raise BrokerDataError(
                f"trading authorization row is missing {exc.args[0]}",
                TRADING_AUTHORIZATION_PROVIDER,
            ) from None
        # A row stored under one venue's key must not authorize another venue,
        # and a loosely-typed flag must never read as "unpaused".
        if stored_venue != venue:
            raise BrokerDataError(
                f"trading authorization row names venue {stored_venue!r} under the key "
                f"for {venue!r}",
                TRADING_AUTHORIZATION_PROVIDER,
            )
        if not isinstance(paused, bool):
            raise BrokerDataError(
                f"trading authorization row has a non-boolean paused {paused!r}",
                TRADING_AUTHORIZATION_PROVIDER,
            )
        if not isinstance(consent_version, str) or not consent_version:
            raise BrokerDataError(
                "trading authorization row has no consent version",
                TRADING_AUTHORIZATION_PROVIDER,
            )
        # Rows written before revocation was kept carry no revoked_at: they were never revoked.
        revoked_at = row.get(_FIELD_REVOKED_AT)
        _require_row_stamp(_FIELD_AUTHORIZED_AT, authorized_at)
        if revoked_at is not None:
            _require_row_stamp(_FIELD_REVOKED_AT, revoked_at)
        return TradingAuthorization(
            user_id=user_id,
            venue=stored_venue,
            consent_version=consent_version,
            authorized_at=authorized_at,
            paused=paused,
            caps=_parse_caps(row.get(_FIELD_CAPS)),
            revoked_at=revoked_at,
        )

    def get(self, user_id: str, venue: str) -> TradingAuthorization | None:
        try:
            row = self._backend(user_id).read(self._key(venue))
        except Exception as exc:
            # Nothing is known about this owner. A storage failure must never
            # read as "no row" (a different answer) or as "authorized" (the
            # dangerous one), so it becomes one typed error.
            raise TradingAuthorizationUnavailableError(
                f"authorization read failed for venue {self._venue(venue)}: {exc}",
                TRADING_AUTHORIZATION_PROVIDER,
            ) from exc
        return None if row is None else self._record(user_id, venue, row)

    def require(self, user_id: str, venue: str) -> TradingAuthorization:
        """The record, standing or revoked, or TradingNotAuthorizedError when the owner never
        authorized this venue. Call BEFORE any credential read. A revoked record still boots
        the engine so its open positions stay managed; its gate refuses new risk."""
        record = self.get(user_id, venue)
        if record is None:
            raise TradingNotAuthorizedError(
                f"no trading authorization for venue {self._venue(venue)} of user {user_id}",
                TRADING_AUTHORIZATION_PROVIDER,
            )
        return record

    def record(
        self,
        user_id: str,
        venue: str,
        *,
        consent_version: str,
        authorized_at: str,
        caps: TradingCaps,
    ) -> TradingAuthorization:
        """Write the owner's authorization over no record or a revoked one, conditionally on
        the record read first. Raises ``TradingAuthorizationConflictError`` when it stands
        already or changed meanwhile."""
        if not consent_version:
            raise ValueError("consent_version is required")
        _require_iso("authorized_at", authorized_at)
        if not isinstance(caps, TradingCaps):
            raise TypeError("caps must be a TradingCaps")
        current = self.get(user_id, venue)
        if current is not None and current.active:
            raise TradingAuthorizationConflictError(
                f"an authorization already stands for venue {venue!r} of user {user_id}"
            )
        authorization = TradingAuthorization(
            user_id=user_id,
            venue=self._venue(venue),
            consent_version=consent_version,
            authorized_at=authorized_at,
            paused=False,
            caps=caps,
            revoked_at=None,
        )
        backend = self._backend(user_id)
        key = self._key(venue)
        if current is None:
            written = backend.write_if_absent_with_attrs(key, _row(authorization), {})
        else:
            written = backend.conditional_replace_json(key, _row(authorization), {}, _row(current))
        if not written:
            raise TradingAuthorizationConflictError(
                f"the authorization for venue {venue!r} of user {user_id} changed meanwhile"
            )
        return authorization

    def set_paused(self, user_id: str, venue: str, paused: bool) -> TradingAuthorization:
        """Pause or resume new orders on a standing authorization, conditionally on the record
        read first: a resume racing a revoke can never un-revoke it."""
        if not isinstance(paused, bool):
            raise TypeError(f"paused must be a bool, got {type(paused).__name__}")
        current = self.require(user_id, venue)
        if not current.active:
            raise TradingNotAuthorizedError(
                f"the trading authorization for venue {venue} of user {user_id} is revoked",
                TRADING_AUTHORIZATION_PROVIDER,
            )
        updated = replace(current, paused=paused)
        if not self._backend(user_id).conditional_replace_json(
            self._key(venue), _row(updated), {}, _row(current)
        ):
            raise TradingAuthorizationConflictError(
                f"the authorization for venue {venue!r} of user {user_id} changed meanwhile"
            )
        return updated

    def revoke(self, user_id: str, venue: str, *, revoked_at: str) -> None:
        """Mark the authorization revoked. Idempotent: no record, or one already revoked, is left
        as it is. Unconditional, so no concurrent write can make a revoke fail."""
        _require_iso("revoked_at", revoked_at)
        current = self.get(user_id, venue)
        if current is None or not current.active:
            return
        self._backend(user_id).write(
            self._key(venue), _row(replace(current, revoked_at=revoked_at))
        )

    def evaluate_order(
        self,
        user_id: str,
        venue: str,
        *,
        order_notional: Decimal,
        current_position_notional: Decimal,
        increases_position: bool,
    ) -> TradingAuthorizationRefusal | None:
        """The one order-path check. ``None`` means: send it.

        An order that does not increase the position always passes, whatever the
        authorization, pause or cap state — an exited position must never be
        trapped by the limits that were meant to bound it.
        """
        if not isinstance(order_notional, Decimal) or not isinstance(
            current_position_notional, Decimal
        ):
            raise TypeError("notionals must be Decimal")
        if order_notional < 0 or current_position_notional < 0:
            raise ValueError("notionals must be >= 0")
        if not increases_position:
            return None
        record = self.get(user_id, venue)
        if record is None or not record.active:
            return TradingAuthorizationRefusal.NOT_AUTHORIZED
        if record.paused:
            return TradingAuthorizationRefusal.PAUSED
        if order_notional > record.caps.max_order_notional:
            return TradingAuthorizationRefusal.ORDER_NOTIONAL_EXCEEDED
        if current_position_notional + order_notional > record.caps.max_position_notional:
            return TradingAuthorizationRefusal.POSITION_NOTIONAL_EXCEEDED
        return None
