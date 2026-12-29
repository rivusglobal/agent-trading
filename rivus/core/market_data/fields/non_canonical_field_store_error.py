"""Raised when an ingestion dispatch targets a store other than the canonical one."""

from __future__ import annotations

from pathlib import Path


class NonCanonicalFieldStoreError(RuntimeError):
    """An ingestion dispatch would write a non-canonical store and publish shared availability.

    The shared field catalog describes the CANONICAL field store only.
    A dispatch into any other root (e.g. an alpha-eval scratch field cache)
    would overwrite shared availability rows with that root's bounds, so it is refused.
    """

    def __init__(self, store_root: Path, canonical_root: Path) -> None:
        self.store_root = store_root
        self.canonical_root = canonical_root
        super().__init__(
            f"Refusing to dispatch field ingestion into store root {store_root}: only the "
            f"canonical field store ({canonical_root}) may publish shared catalog availability."
        )
