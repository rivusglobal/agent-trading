"""Raised when a consolidated-shard key does not name a month or year window."""

from __future__ import annotations


class UnrecognisedShardKeyError(ValueError):
    """A shard key whose suffix is not ``_YYYYMM_M.feather`` or ``_YYYY_Y.feather``.

    A programming/layout error, not a corrupt file: the tiered readers re-raise
    it instead of treating the shard as "corrupt, skipping".
    """
