"""Errors of ``rivus.core.market_data.coordination``."""

from __future__ import annotations


class CoordinationKeyCollisionError(RuntimeError):
    """A coordination claim landed on a row that is not a coordination row.

    Raised by :meth:`PostgresBackend.try_claim` when the target ``(pk, sk)``
    already holds a row with a NULL ``expires_at``. Such a row can never
    expire, so treating the failed claim as "held by a peer" would make the
    guarded work be skipped silently and permanently. This is a key-namespace
    bug in the caller, not a transient condition — do not retry on it.
    """
