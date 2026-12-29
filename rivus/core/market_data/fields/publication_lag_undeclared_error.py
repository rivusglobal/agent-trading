"""Raised when a dispatched source's family declares no prewarm publication lag."""

from __future__ import annotations


class PublicationLagUndeclaredError(KeyError):
    """``FIELD_PREWARM_PUBLICATION_LAG_DAYS`` has no entry for this source's family.

    There is no default lag: an undeclared family would let a dispatch prove days the
    vendor may not have published yet, so it fails loudly instead.
    """

    def __init__(self, client: str, family: str) -> None:
        self.client = client
        self.family = family
        super().__init__(
            f"Source {client!r} is in ingestion family {family!r}, which has no entry in "
            "FIELD_PREWARM_PUBLICATION_LAG_DAYS; declare its publication lag there."
        )
