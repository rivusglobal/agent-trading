"""The HTTP transport failure classes the entry point installs through
:func:`set_http_transport_errors`; callers read
:func:`require_http_transport_errors`.
"""

from __future__ import annotations

_http_transport_errors: tuple[type[Exception], ...] | None = None


def set_http_transport_errors(error_types: tuple[type[Exception], ...]) -> None:
    """Install the connection and timeout classes this process's HTTP clients raise."""
    global _http_transport_errors
    _http_transport_errors = error_types


def require_http_transport_errors() -> tuple[type[Exception], ...]:
    """The installed classes; raises when this process never installed them."""
    if _http_transport_errors is None:
        raise RuntimeError(
            "HTTP transport error types are not installed; "
            "the program's start-up code must install them "
            "(rivus.adapters.local.bootstrap.compose_local does)"
        )
    return _http_transport_errors
