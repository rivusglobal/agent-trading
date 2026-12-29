"""The one validity check every store transaction ``delete_prefix`` runs before listing or SQL."""

from __future__ import annotations


def check_delete_prefix(prefix: str) -> None:
    """Refuse a prefix that could delete more than one directory-style subtree.

    Valid: ``a/b/`` (non-empty, ends in ``/``, no empty, ``.`` or ``..`` segment). ``a`` would
    also match ``ab``; ``./`` and ``../`` would resolve to the whole store on a file backend.
    """
    if not prefix.endswith("/") or any(seg in ("", ".", "..") for seg in prefix[:-1].split("/")):
        raise ValueError(
            "delete_prefix needs a directory-style prefix ending in '/' with no empty, '.' "
            f"or '..' segment: {prefix!r}"
        )
