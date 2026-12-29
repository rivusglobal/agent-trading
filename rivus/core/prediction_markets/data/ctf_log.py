"""One ERC-1155 contract log of a Polygon transaction receipt."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class CtfLog:
    """One log of a Polygon receipt: the fields the ERC-1155 balance decoder reads."""

    address: str
    topics: tuple[str, ...]
    data: str

    @classmethod
    def parse(cls, raw: Mapping[str, object]) -> CtfLog:
        """A log from its RPC or stored JSON object; any other key is ignored."""
        address, topics, data = raw["address"], raw["topics"], raw["data"]
        if not (
            isinstance(address, str)
            and isinstance(topics, list)
            and all(isinstance(topic, str) for topic in topics)
            and isinstance(data, str)
        ):
            raise TypeError("a receipt log needs a str address, a list of str topics, str data")
        return cls(address, tuple(topics), data)

    def stored(self) -> dict[str, object]:
        return {"address": self.address, "topics": list(self.topics), "data": self.data}
