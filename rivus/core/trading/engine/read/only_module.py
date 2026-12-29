"""Make a module's attributes unassignable after import (hardening, not a security boundary).

After import every ``module.attr = value`` / ``del module.attr`` is refused, through any alias (this
also blocks ``importlib.reload`` and ``monkeypatch.setattr``). It does NOT protect ``__dict__`` or
function ``__globals__``: the strategy AST gate bans the primitives that reach them.
"""

import sys
from types import ModuleType


class ReadOnlyModule(ModuleType):
    """Module type whose attributes cannot be rebound or deleted."""

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError(f"module {self.__name__!r} is read-only: cannot set {name!r}")

    def __delattr__(self, name: str) -> None:
        raise AttributeError(f"module {self.__name__!r} is read-only: cannot delete {name!r}")


def freeze_module(module_name: str) -> None:
    """Freeze ``module_name`` once the process entry has imported it; a second call is a no-op."""
    module = sys.modules[module_name]
    if type(module) is not ReadOnlyModule:
        module.__class__ = ReadOnlyModule
