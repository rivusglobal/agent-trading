"""Which instant a persisted signal row's timestamp names; the store holds both
conventions.

``BAR_START`` (``AlphaIcRunner``): row ``t`` includes the close of the bar starting at
``t``, knowable at ``t + signal_period``. ``AS_OF`` (field IC and engine scores):
knowable at ``t``. An absent ``row_key`` is evidence of neither.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Final, Mapping

from rivus.core.infra.storage.block_field import enum_value

SIGNAL_ROW_KEY_FIELD: Final[str] = "row_key"


class SignalRowKey(StrEnum):
    BAR_START = "bar_start"
    AS_OF = "as_of"


class SignalRowKeyConflictError(ValueError):
    """A write would merge rows of one convention into an artifact recording the other.

    The parquet is a cell-wise union of every write, so one artifact can carry
    only one ``row_key``; a mismatch means the alpha's family changed context kind
    and its old rows would be cut by the wrong rule.
    """

    def __init__(self, *, stem: str, recorded: "SignalRowKey", incoming: "SignalRowKey") -> None:
        self.stem = stem
        self.recorded = recorded
        self.incoming = incoming
        super().__init__(
            f"signal artifact {stem} records row_key={recorded.value!r}; refusing to merge "
            f"rows keyed {incoming.value!r} into it (one parquet, one convention)"
        )


def signal_row_key_from_meta(meta: Mapping[str, object]) -> SignalRowKey | None:
    """The ``row_key`` a ``.meta.json`` records, or ``None`` if it records none."""
    if SIGNAL_ROW_KEY_FIELD not in meta:
        return None
    return enum_value(SignalRowKey)(meta[SIGNAL_ROW_KEY_FIELD])
