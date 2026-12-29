"""Small value types and enums of ``rivus.core.market_data.bar_stream.broker``."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping

from rivus.core.market_data.bar_stream.broker.client import NatsClient
from rivus.core.market_data.bar_stream.constant import NATS_PUBLISH_TIMEOUT_SECONDS


@dataclass(frozen=True)
class NatsBarStreamPublisherConfig:
    stream_for_feed: Mapping[str, str]
    timeout_seconds: float = NATS_PUBLISH_TIMEOUT_SECONDS

    def __post_init__(self) -> None:
        if not self.stream_for_feed:
            raise ValueError("stream_for_feed must name at least one feed")
        if any(not feed or not stream for feed, stream in self.stream_for_feed.items()):
            raise ValueError("stream_for_feed has a blank feed or stream name")
        if self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        object.__setattr__(self, "stream_for_feed", MappingProxyType(dict(self.stream_for_feed)))


@dataclass(frozen=True)
class NatsConnection:
    """``jetstream`` is nats-py's ``JetStreamContext``, built with ``api_prefix`` (the same prefix
    the raw ``DIRECT.GET`` request of the publisher uses).

    JetStream API errors (``nats.js.errors.APIError``, with ``err_code``) pass through
    unwrapped: the publisher maps err_code 10071 (wrong last sequence) to
    ``WriterFencedError``; this module only owns connect failures.
    """

    client: NatsClient
    jetstream: Any
    api_prefix: str
    _close_lock: asyncio.Lock = field(default_factory=asyncio.Lock, repr=False, compare=False)

    @property
    def is_closed(self) -> bool:
        """True once reconnect attempts ran out or ``close`` ran; callers must stop."""
        return self.client.is_closed

    async def close(self) -> None:
        """Flush pending publishes and subscriptions, then close.

        Idempotent and safe to call concurrently. If the drain fails the client is closed
        anyway and the drain error propagates.
        """
        async with self._close_lock:
            if self.client.is_closed:
                return
            try:
                await self.client.drain()
            finally:
                if not self.client.is_closed:
                    await self.client.close()
