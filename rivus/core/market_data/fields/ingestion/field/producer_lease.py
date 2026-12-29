"""One writer per produced field: a TTL claim on ``field-producer/<field>``.

``hold()`` is both acquire and renew. The store's ``try_claim`` never re-wins a
live claim for a new call, so renewal releases this holder's own claim and claims
again; ``True`` means this holder owns the key for another TTL from now. A peer
can win the key in the instant between the two calls; this holder then sees
``False`` and must not write -- there is never a moment two holders both see
``True``. Every writer (the engine producer before every write, the manual
backfill job before its writes) calls ``hold()`` and writes only on ``True``.

Known limit (acceptable for paper): ``FieldStore.append`` is read-modify-write
plus rename with no fencing token, so a holder that stalls past its TTL between
``hold()`` and its write can still overwrite a successor's append.
"""

from __future__ import annotations

from rivus.core.market_data.fields.ingestion.constant import (
    FIELD_PRODUCER_LEASE_KEY_PREFIX,
    FIELD_PRODUCER_LEASE_TTL_SECONDS,
)
from rivus.core.market_data.fields.ingestion.coordination_claims import CoordinationClaims


class FieldProducerLease:
    """This holder's claim on one produced field."""

    def __init__(self, backend: CoordinationClaims, field_name: str, owner: str) -> None:
        self.key = f"{FIELD_PRODUCER_LEASE_KEY_PREFIX}{field_name}"
        self.owner = owner
        self._backend = backend
        self._held = False

    def hold(self) -> bool:
        """Acquire or renew for ``FIELD_PRODUCER_LEASE_TTL_SECONDS``; ``False`` = a peer holds it.

        Only a renewal releases first: a first acquisition never issues a release.
        """
        if self._held:
            self._backend.release_claim(self.key, owner=self.owner)
        self._held = self._backend.try_claim(
            self.key, owner=self.owner, ttl_seconds=FIELD_PRODUCER_LEASE_TTL_SECONDS
        )
        return self._held

    def release(self) -> None:
        if self._held:
            self._backend.release_claim(self.key, owner=self.owner)
            self._held = False
