"""``InstrumentMinimumDeclaring``: a constructor that needs a minimum cross-section.

Separate from the ``PortfolioConstructor`` protocol so duck-typed constructors still
satisfy that one. Only a constructor with a hard minimum declares it
(``TopNConstructor``: both legs).
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable


@runtime_checkable
class InstrumentMinimumDeclaring(Protocol):
    """Declares the fewest scored instruments the constructor can build a book from."""

    @property
    def required_instruments(self) -> int:
        """The minimum number of scored instruments ``build`` accepts."""
        ...
