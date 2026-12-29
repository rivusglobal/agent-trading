"""The slice of ``nats.aio.client.Client`` the shared bar stream uses."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from nats.aio.msg import Msg
    from nats.js import JetStreamContext


class NatsClient(Protocol):
    @property
    def is_closed(self) -> bool: ...

    def jetstream(
        self,
        *,
        prefix: str = ...,
        domain: str | None = ...,
        timeout: float = ...,
        publish_async_max_pending: int = ...,
    ) -> JetStreamContext: ...

    async def request(self, subject: str, payload: bytes, timeout: float) -> Msg: ...

    async def drain(self) -> None: ...

    async def close(self) -> None: ...
