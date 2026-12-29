"""Errors of ``rivus.core.infra.storage.range_reads``."""

from __future__ import annotations


class RangeReadVersionChangedError(Exception):
    """The object no longer has the version a ``RangeReadFile`` pinned at open.

    Never retried or completed: mixed versions can decode to a plausible frame.
    """
