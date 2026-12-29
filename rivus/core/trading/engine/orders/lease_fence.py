"""Send-time engine-lease fence: new risk is admitted only while the lease is provably held.

The supervisor that holds an engine's lease (``EngineSupervisor``) renews it against the store; the
engine child holds no store, so the supervisor publishes the lease's expiry as one timestamp file
after every renewal (``LeaseValidityPublisher``) and the child reads it at the last moment before a
send (``LeaseFencedAdmission``). An expired, missing, forged (symlink, foreign owner,
group/other-writable) or unparseable file declines the order with ``ENGINE_LEASE_UNPROVEN``:
nothing is sent. The pending-order queue drops a refused entry, so renewal sends nothing stale. A
reduce-only order (a protective exit) is never refused by the lease, so an engine that lost its
lease can still flatten.

A leased engine's parent sets ``ENGINE_LEASE_FILE_ENV`` (the exact file) and
``ENGINE_LEASE_OWNER_UID_ENV`` (the supervisor's uid) in the child's environment; an engine without
them is not server-managed and carries no lease (the same convention as ``RIVUS_LEASE_EPOCH``).
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Final, Optional, Protocol

from rivus.core.contracts.types import OrderDeclineReason
from rivus.core.market_data.local_file_io import UntrustedFileError, require_local_file_io
from rivus.core.trading.engine.orders.admission import OrderAdmissionGate, OrderAdmissionRequest

logger = logging.getLogger(__name__)

ENGINE_LEASE_FILE_ENV: Final = "RIVUS_ENGINE_LEASE_FILE"
ENGINE_LEASE_OWNER_UID_ENV: Final = "RIVUS_ENGINE_LEASE_OWNER_UID"
_EXPIRY_FILE_NAME: Final = "expiry"


class LeaseValidityUnreadableError(Exception):
    """The published lease expiry is missing, forged, unreadable or not a timezone-aware time."""


class LeaseValiditySource(Protocol):
    def valid_until(self) -> datetime:
        """The instant until which the lease is held; raises ``LeaseValidityUnreadableError``."""
        ...


@dataclass(frozen=True)
class LeaseValidityLocation:
    """Where the supervisor published the expiry and the uid it published it as."""

    path: Path
    owner_uid: int


class LeaseValidityPublisher:
    """The supervisor's end: a private directory (``mkdtemp``, mode 0700, this uid) holding the
    one expiry file, replaced atomically through a ``mkstemp`` file (mode 0600) in that
    directory. No path is derived from the engine id, so no other user can pre-create or
    symlink it."""

    def __init__(self) -> None:
        self._dir = require_local_file_io().make_private_dir("rivus_engine_lease_")
        self.location = LeaseValidityLocation(self._dir / _EXPIRY_FILE_NAME, os.getuid())

    def publish(self, valid_until: datetime) -> None:
        require_local_file_io().replace_private_bytes(
            self.location.path, valid_until.isoformat().encode()
        )

    def close(self) -> None:
        require_local_file_io().remove_tree(self._dir)


@dataclass(frozen=True)
class FileLeaseValidity:
    """The engine child's end. The file is opened without following a symlink and judged by its
    own descriptor: a regular file, owned by this process's uid or by the supervisor's, with no
    group or other write bit. Anything else is unreadable, never an unexpired lease."""

    location: LeaseValidityLocation

    def valid_until(self) -> datetime:
        path = self.location.path
        try:
            body = require_local_file_io().read_trusted_bytes(path, self.location.owner_uid)
        except UntrustedFileError as exc:
            raise LeaseValidityUnreadableError(f"{path}: {exc}") from exc
        text = body.decode()
        try:
            expiry = datetime.fromisoformat(text.strip())
        except ValueError as exc:
            raise LeaseValidityUnreadableError(f"{path}: {text!r}") from exc
        if expiry.tzinfo is None:
            raise LeaseValidityUnreadableError(f"{path}: timestamp has no timezone")
        return expiry


def lease_validity_from_env(
    file: Optional[str], owner_uid: Optional[str]
) -> Optional[FileLeaseValidity]:
    """The child's lease source from its two environment values; ``None`` for an unleased engine."""
    if file is None and owner_uid is None:
        return None
    if file is None or owner_uid is None:
        raise ValueError(
            f"{ENGINE_LEASE_FILE_ENV} and {ENGINE_LEASE_OWNER_UID_ENV} are set together or not "
            "at all"
        )
    return FileLeaseValidity(LeaseValidityLocation(Path(file), int(owner_uid)))


class LeaseFencedAdmission:
    """An ``OrderAdmissionGate`` that refuses new risk once the engine's lease is unproven."""

    def __init__(
        self,
        inner: OrderAdmissionGate,
        validity: LeaseValiditySource,
        now: Callable[[], datetime],
    ) -> None:
        self._inner = inner
        self._validity = validity
        self._now = now

    def admit(self, request: OrderAdmissionRequest) -> Optional[OrderDeclineReason]:
        if request.reduce_only:
            return self._inner.admit(request)
        try:
            valid_until = self._validity.valid_until()
        except LeaseValidityUnreadableError as exc:
            logger.exception("live_order_refused_lease_unreadable", extra={"reason": str(exc)})
            return OrderDeclineReason.ENGINE_LEASE_UNPROVEN
        if self._now() >= valid_until:
            logger.error(
                "live_order_refused_lease_expired", extra={"valid_until": valid_until.isoformat()}
            )
            return OrderDeclineReason.ENGINE_LEASE_UNPROVEN
        return self._inner.admit(request)
