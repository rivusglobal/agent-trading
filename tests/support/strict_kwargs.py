"""Keep boto3-style test fakes strict: reject keywords the real API call would not take."""

import functools
from collections.abc import Callable
from typing import ParamSpec, TypeVar

_P = ParamSpec("_P")
_R = TypeVar("_R")


def strict_kwargs(*allowed: str) -> Callable[[Callable[_P, _R]], Callable[_P, _R]]:
    def decorate(fn: Callable[_P, _R]) -> Callable[_P, _R]:
        @functools.wraps(fn)
        def wrapper(*args: _P.args, **kwargs: _P.kwargs) -> _R:
            unknown = set(kwargs) - set(allowed)
            if unknown:
                raise TypeError(f"{fn.__name__}() got unexpected keyword(s) {sorted(unknown)}")
            return fn(*args, **kwargs)

        return wrapper

    return decorate
