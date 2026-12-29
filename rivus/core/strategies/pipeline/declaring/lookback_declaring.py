"""``LookbackDeclaring``: a family declares the history bars its scores need."""

from __future__ import annotations

from typing import Protocol, runtime_checkable


@runtime_checkable
class LookbackDeclaring(Protocol):
    def required_lookback_bars(self) -> int:
        """Bars of history, at the strategy's frequency, before the first valid score."""
        ...


def collect_required_lookback_bars(family: object) -> int:
    """The history a family declares it needs, else 0 (it declares none)."""
    if isinstance(family, LookbackDeclaring):
        return family.required_lookback_bars()
    return 0
