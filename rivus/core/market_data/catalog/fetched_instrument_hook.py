"""The recorder a successful live fetch hands its instrument to, so the catalog marks it.

The library never writes the catalog: the app installs the recorder once at process start
(:func:`rivus.entry.compose.compose`). A process that installed none (a library-only caller)
records nothing.
"""

from __future__ import annotations

import logging
from collections.abc import Callable

from rivus.core.infra.storage.io_errors import STORE_IO_ERRORS_BASE

logger = logging.getLogger(__name__)

_RECORDER_ERRORS: tuple[type[Exception], ...] = (
    *STORE_IO_ERRORS_BASE,
    RuntimeError,
    ValueError,
    LookupError,
    TypeError,
    AttributeError,
    ArithmeticError,
)

_recorder: Callable[[str], None] | None = None


def set_fetched_instrument_recorder(recorder: Callable[[str], None]) -> None:
    global _recorder
    _recorder = recorder


def record_fetched_instrument(instrument_id: str) -> None:
    """Tell the installed recorder that vendor bars for ``instrument_id`` were just fetched."""
    recorder = _recorder
    if recorder is None:
        return
    try:
        recorder(instrument_id)
    except _RECORDER_ERRORS as exc:
        logger.warning(
            "fetched_instrument_recorder_failed",
            extra={
                "instrument_id": instrument_id,
                "error_type": type(exc).__name__,
                "error": str(exc),
            },
            exc_info=True,
        )


def clear_fetched_instrument_recorder() -> None:
    global _recorder
    _recorder = None
