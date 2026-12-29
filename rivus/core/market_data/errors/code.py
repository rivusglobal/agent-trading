"""Base class of exceptions whose class name is a stored or wire value."""

from __future__ import annotations

from typing import ClassVar


class CodedError(Exception):
    """An exception carrying the stable ``code`` stored or sent in place of its class name,
    so renames never change persisted rows. Read ``exc.code``, never
    ``type(exc).__name__``.
    """

    code: ClassVar[str]

    def __init_subclass__(cls) -> None:
        super().__init_subclass__()
        if "code" not in cls.__dict__:
            raise TypeError(f"{cls.__qualname__} must declare its stable code")


def stored_class_name(exc: BaseException) -> str:
    """The class name a stored row or report reason carries: ``code`` for a ``CodedError``."""
    return exc.code if isinstance(exc, CodedError) else type(exc).__name__


def stored_repr(exc: BaseException) -> str:
    """``repr(exc)`` with a ``CodedError``'s ``code`` in place of its class name."""
    text = repr(exc)
    return exc.code + text[len(type(exc).__name__) :] if isinstance(exc, CodedError) else text
