"""Hand a worker thread's result or exception to the thread that waits on it."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import Future
from types import TracebackType
from typing import Generic, TypeVar

T = TypeVar("T")


class ThreadHandoff(Generic[T]):
    """Thread target that settles ``outcome`` with ``fn()``'s value or its exception.

    ``future.result()`` re-raises the original exception object, so its type survives the
    thread boundary. Public ``concurrent.futures`` API only. Any ``BaseException`` is delivered,
    never printed by the thread excepthook.
    """

    def __init__(self, outcome: Future[T], fn: Callable[[], T]) -> None:
        self._outcome = outcome
        self._fn = fn

    def __call__(self) -> None:
        with self:
            self._outcome.set_result(self._fn())

    def __enter__(self) -> ThreadHandoff[T]:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> bool:
        if exc is None:
            return False
        self._outcome.set_exception(exc)
        return True
