"""``FieldsDeclaring`` — the pipeline-``Strategy`` external-field declaration surface.

Read in exactly one place —
:func:`rivus.core.strategies.capabilities.strategy_required_fields` — called by the
two trusted parents that copy the declaration onto ``RivusConfig.required_fields``: the
backtest closure (``materialize_closure``) and the paper/live engine boot
(``declare_engine_fields``), both before the field gate, producer and field store read
it. A strategy that does not implement it reads no external field.
"""

from __future__ import annotations

from typing import Protocol, Tuple, runtime_checkable


@runtime_checkable
class FieldsDeclaring(Protocol):
    """Declares the external (non-bar) field names a strategy instance reads."""

    def required_fields(self) -> Tuple[str, ...]:
        """Return every external field name ``target_intents`` reads via ``ctx``."""
        ...
