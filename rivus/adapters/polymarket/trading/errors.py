"""Errors of ``rivus.core.trading.engine.polymarket``."""

from __future__ import annotations

from typing import ClassVar

from rivus.core.market_data.errors.code import CodedError


class PolymarketClobCallUnavailableError(CodedError, RuntimeError):
    """A CLOB read or cancel did not answer within its wall-clock budget, or
    was refused because earlier calls are still blocked on the network. The
    venue's answer is unknown; nothing about it may be inferred."""

    code: ClassVar[str] = "PolymarketClobCallUnavailable"


class PolymarketClobError(CodedError):
    """A CLOB call or its answer was unusable: nothing can be signed or concluded from it."""

    code: ClassVar[str] = "PolyException"


class PolymarketClobApiError(PolymarketClobError):
    """The CLOB refused a request (``status_code`` and its ``error_msg`` body), or the transport
    failed (``status_code`` is ``None`` and ``error_msg`` is the error type only)."""

    code: ClassVar[str] = "PolyApiException"

    def __init__(self, status_code: int | None, error_msg: object) -> None:
        super().__init__(f"status_code={status_code}, error_message={error_msg}")
        self.status_code = status_code
        self.error_msg = error_msg
