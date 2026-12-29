"""An opaque number a strategy may look at but never size or price from.

``ctx.get_wallet_positions(wallet, include_pre_activation=True)`` wraps every quantity and price
of the wallet's full holdings in :class:`InformationalValue`. It compares, tests for truth and
prints, so a strategy can reconcile ("does the target still hold this market, long or short?"),
but every arithmetic operator and every numeric conversion (``float``, ``int``, ``round``,
``abs``, unary minus, ``math.floor`` ...) raises :class:`InformationalSizingError`, and so does
any order field holding one (``TradingIntent``, ``Signal``). Sizing that touches it therefore
raises at the first operation, before any order exists.

Limits: this is a guard against sizing by mistake, not against deliberate laundering. Code that
parses the printed form back into a number, or reconstructs it from comparisons, gets a plain
number the engine cannot tell apart. Control flow is not tainted either: a strategy that picks
WHICH market to buy from the informational rows, at a weight it computes from something else,
is not caught here.

The wrapped number is not an attribute of the wrapper: it lives in a module-private table keyed
by the wrapper's identity, so ``._value``, ``vars``, ``__getstate__`` and ``__reduce_ex__`` do
not hand back a plain number. ``copy`` keeps the same wrapper; pickling raises (a pickle would
carry the plain number). It is unhashable: a hash consistent with equality against a plain
number would hand the number back.
"""

from __future__ import annotations

import weakref
from decimal import Decimal
from typing import NoReturn

from rivus.core.contracts.errors import CandidateContractViolationError
from rivus.core.infra.process.state import ProcessMap


class InformationalSizingError(CandidateContractViolationError):
    """An informational value (a followed wallet's full pre-activation holdings, read through
    ``ctx.get_wallet_positions(wallet, include_pre_activation=True)``) reached arithmetic, a
    numeric conversion or an order field. Those holdings are context and reconciliation only,
    never a buy instruction: the strategy must size from the default, activation-relative read.
    """


# id(wrapper) -> its number; an entry is dropped when its wrapper is collected.
_HIDDEN: ProcessMap[int, Decimal] = ProcessMap()


def _number_of(value: "InformationalValue") -> Decimal:
    return _HIDDEN[id(value)]


class InformationalValue:
    """``value`` for looking at only. See the module docstring for what raises."""

    __slots__ = ("__weakref__",)

    def __init__(self, value: Decimal) -> None:
        if type(value) is not Decimal:
            raise TypeError(f"an informational value wraps a Decimal, got {type(value).__name__}")
        key = id(self)
        _HIDDEN[key] = value
        weakref.finalize(self, _HIDDEN.pop, key, None)

    def __repr__(self) -> str:
        return f"InformationalValue({_number_of(self)})"

    __str__ = __repr__

    def __format__(self, spec: str) -> str:
        return format(repr(self), spec)

    def __bool__(self) -> bool:
        return bool(_number_of(self))

    # Unhashable: defining __eq__ without __hash__ makes Python set __hash__ to None. A hash
    # consistent with __eq__ (equal to a plain number) would expose the number for an integer
    # value, so an informational value is never a dict key or set member.

    def __copy__(self) -> "InformationalValue":
        return self

    def __deepcopy__(self, memo: object) -> "InformationalValue":
        return self

    def _refuse_pickle(self, *_args: object) -> NoReturn:
        raise TypeError(
            "an informational value cannot be pickled or have its state read: that would hand "
            "back the plain number it hides"
        )

    __getstate__ = __reduce__ = __reduce_ex__ = _refuse_pickle

    def _other(self, other: object) -> Decimal | int | float | None:
        if isinstance(other, InformationalValue):
            return _number_of(other)
        if isinstance(other, (Decimal, int, float)):
            return other
        return None

    def __eq__(self, other: object) -> bool:
        value = self._other(other)
        return NotImplemented if value is None else _number_of(self) == value

    def __lt__(self, other: object) -> bool:
        value = self._other(other)
        return NotImplemented if value is None else _number_of(self) < value

    def __le__(self, other: object) -> bool:
        value = self._other(other)
        return NotImplemented if value is None else _number_of(self) <= value

    def __gt__(self, other: object) -> bool:
        value = self._other(other)
        return NotImplemented if value is None else _number_of(self) > value

    def __ge__(self, other: object) -> bool:
        value = self._other(other)
        return NotImplemented if value is None else _number_of(self) >= value

    def _refuse(self, *_args: object) -> NoReturn:
        raise InformationalSizingError(
            f"{self!r} is informational (a followed wallet's full holdings, pre-activation "
            "included): it cannot be used in arithmetic, converted to a number or sized from. "
            "Size from ctx.get_wallet_positions(wallet), the activation-relative read"
        )

    __float__ = __int__ = __index__ = __complex__ = _refuse
    __round__ = __trunc__ = __floor__ = __ceil__ = _refuse
    __abs__ = __neg__ = __pos__ = __invert__ = _refuse
    __add__ = __radd__ = __sub__ = __rsub__ = _refuse
    __mul__ = __rmul__ = __truediv__ = __rtruediv__ = _refuse
    __floordiv__ = __rfloordiv__ = __mod__ = __rmod__ = _refuse
    __divmod__ = __rdivmod__ = __pow__ = __rpow__ = _refuse


def refuse_informational(owner: str, **fields: object) -> None:
    """Raise :class:`InformationalSizingError` when any of ``fields`` is informational."""
    for name, value in fields.items():
        if isinstance(value, InformationalValue):
            raise InformationalSizingError(
                f"{owner}.{name} is {value!r}: an order cannot be sized or priced from "
                "informational wallet positions"
            )
