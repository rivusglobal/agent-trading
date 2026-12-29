"""Typed result of reading one consolidated shard through the shard-membership mask."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Generic, TypeVar

PayloadT = TypeVar("PayloadT")


@dataclass(frozen=True)
class ShardRead(Generic[PayloadT]):
    """Rows served by one shard plus how many misfiled rows the mask dropped.

     A shard with ``misfiled_dropped > 0`` holds rows its filename does not name,
    so it cannot be trusted to cover its month: the tiered readers do
     not mark it covered and lower tiers fill the hole.
    """

    payload: PayloadT
    misfiled_dropped: int
