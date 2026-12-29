"""A venue exception described by type and raising frame only.

Venue error text can embed a request URL with the funder wallet or a raw body, so
persisted, emailed or logged live-order errors use these helpers. Names must be plain
identifiers without long hex runs, else a placeholder.
"""

from __future__ import annotations

import os
import re
import traceback

from rivus.core.infra.failures.errors import CapturedCauseError
from rivus.core.market_data.errors.code import stored_class_name

_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,63}")
_FILE_NAME = re.compile(r"[A-Za-z0-9_.<>-]{1,64}")
# A run this long of hex digits (counted across ``_``/``.`` separators, so
# ``Err_FEEDFACE_CAFEBEEF_...`` cannot hide one) is an address or a hash. Known,
# accepted false positive: a genuine name that is mostly hex letters, e.g.
# ``DeadBeefCafeBabeError``, is also replaced by the placeholder.
_HEX_RUN = re.compile(r"[0-9A-Fa-f]{16,}")
_SEPARATORS = re.compile(r"[_.]")
_UNSAFE_TYPE_NAME = "Exception"
_UNSAFE_FRAME_NAME = "frame"
_UNSAFE_FILE_NAME = "file"
_NO_TRACEBACK = "no traceback"


def _plain(name: str, pattern: re.Pattern[str]) -> bool:
    return (
        pattern.fullmatch(name) is not None and _HEX_RUN.search(_SEPARATORS.sub("", name)) is None
    )


def exception_type_name(exc: BaseException) -> str:
    """``type(exc).__name__`` if it is a plain identifier, else ``"Exception"``."""
    if isinstance(exc, CapturedCauseError):
        return exc.error_type
    name = stored_class_name(exc)
    return name if _plain(name, _IDENTIFIER) else _UNSAFE_TYPE_NAME


def exception_origin(exc: BaseException) -> str:
    """``"<file>:<line> <function>"`` of the raising frame, or ``"no traceback"``."""
    if isinstance(exc, CapturedCauseError):
        return exc.frame or _NO_TRACEBACK
    frames = traceback.extract_tb(exc.__traceback__)
    if not frames:
        return _NO_TRACEBACK
    origin = frames[-1]
    file_name = os.path.basename(origin.filename)
    if not _plain(file_name, _FILE_NAME):
        file_name = _UNSAFE_FILE_NAME
    function = origin.name if _plain(origin.name, _IDENTIFIER) else _UNSAFE_FRAME_NAME
    return f"{file_name}:{origin.lineno} {function}"


def exception_label(exc: BaseException) -> str:
    """``"<Type> at <file>:<line> <function>"``: never the exception's text."""
    return f"{exception_type_name(exc)} at {exception_origin(exc)}"


def exception_type_and_origin(exc: BaseException) -> tuple[str, str]:
    """``(type name, raising frame)``: the two log fields of a text-free exception record."""
    return exception_type_name(exc), exception_origin(exc)
