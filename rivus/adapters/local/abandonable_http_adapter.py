"""``requests`` transport behaviour venue adapters share: sockets an abandoning caller can
shut, and which failures prove a request never reached the venue."""

from __future__ import annotations

import socket
from collections.abc import Mapping
from functools import partial

from requests.adapters import HTTPAdapter
from requests.exceptions import ConnectionError as RequestsConnectionError
from requests.exceptions import ConnectTimeout
from requests.models import PreparedRequest
from urllib3.connection import HTTPConnection
from urllib3.connectionpool import HTTPConnectionPool
from urllib3.exceptions import MaxRetryError, NewConnectionError

from rivus.core.trading.execution.call_abandonment import CallAbandonment


def never_sent(exc: Exception) -> bool:
    """True for a connect timeout, DNS failure or refused connection: no request bytes left.

    A proxy, TLS, reset or read failure is not one of these: the venue may have the request.
    """
    if isinstance(exc, ConnectTimeout):
        return True
    if isinstance(exc, RequestsConnectionError):
        args = exc.args
        return (
            len(args) == 1
            and isinstance(args[0], MaxRetryError)
            and isinstance(args[0].reason, NewConnectionError)
        )
    return False


def _shutdown(sock: socket.socket) -> None:
    """Shut both directions: a ``recv`` blocked in the worker returns EOF at
    once (``close`` alone does not wake a receive blocked in another thread)."""
    try:
        sock.shutdown(socket.SHUT_RDWR)
    except OSError:  # sanctioned: socket I/O; already closed by its own worker
        return


class AbandonableHTTPAdapter(HTTPAdapter):
    """``HTTPAdapter`` that registers every socket it opens with ``abandonment``.

    The hook is the TCP socket, registered before proxy tunnel, TLS or any byte is read, so shutting
    it ends the worker at whichever stage a dripping peer holds it; a socket opened after
    abandonment is shut as it opens.
    """

    def __init__(self, abandonment: CallAbandonment) -> None:
        super().__init__()
        self._abandonment = abandonment
        self._hooked_pools: set[int] = set()

    def get_connection_with_tls_context(
        self,
        request: PreparedRequest,
        verify: bool | str,
        proxies: Mapping[str, str] | None = None,
        cert: str | tuple[str, str] | None = None,
    ) -> HTTPConnectionPool:
        pool = super().get_connection_with_tls_context(
            request,
            verify,
            proxies=dict(proxies) if proxies is not None else None,
            cert=cert,
        )
        if id(pool) not in self._hooked_pools:
            self._hooked_pools.add(id(pool))
            abandonment = self._abandonment
            base = pool.ConnectionCls
            if not issubclass(base, HTTPConnection):
                raise TypeError(
                    f"Expected HTTPConnection subclass on pool.ConnectionCls, got {base!r}"
                )

            def _new_conn(connection: HTTPConnection) -> socket.socket:
                sock: socket.socket = base._new_conn(connection)
                abandonment.on_abandon(partial(_shutdown, sock))
                return sock

            pool.ConnectionCls = type(base.__name__, (base,), {"_new_conn": _new_conn})
        return pool
