"""Typed boundary for a stored ``universe`` key (the declared instrument superset).

The only reader of the raw key; everything else holds a ``UniverseRef``. Absent and
malformed are distinct states, never an empty list: ``instruments``/``as_list``/
``to_wire`` raise on malformed, so branch on ``kind`` or call
``instruments_or_empty``.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum

from rivus.core.infra.storage.block_field import stored_list, stored_text

logger = logging.getLogger(__name__)

_UNIVERSE_KEY = "universe"


class UniverseKind(StrEnum):
    ABSENT = "absent"
    DECLARED = "declared"
    MALFORMED = "malformed"
    MALFORMED_ELEMENTS = "malformed_elements"


class UniverseMalformedError(TypeError, ValueError):
    def __init__(self, offending_type: str) -> None:
        super().__init__(f"universe must be a list of strings, got {offending_type}")
        self.offending_type = offending_type


class UniverseAbsentError(KeyError):
    pass


@dataclass(frozen=True)
class UniverseRef:
    kind: UniverseKind
    _items: tuple[str, ...]
    malformed_type: str | None

    def __post_init__(self) -> None:
        if self.kind is not UniverseKind.DECLARED and self._items:
            raise ValueError(f"a {self.kind} universe cannot carry instruments")
        if self.malformed != (self.malformed_type is not None):
            raise ValueError("malformed_type is set exactly when the universe is malformed")

    @property
    def declared(self) -> bool:
        return self.kind is UniverseKind.DECLARED

    @property
    def malformed(self) -> bool:
        return self.kind in (UniverseKind.MALFORMED, UniverseKind.MALFORMED_ELEMENTS)

    @property
    def instruments(self) -> tuple[str, ...]:
        if self.malformed:
            raise UniverseMalformedError(str(self.malformed_type))
        return self._items

    def instruments_or_empty(self) -> tuple[str, ...]:
        """Instruments, with a malformed universe deliberately read as empty."""
        return self._items

    def as_list(self) -> list[str]:
        return list(self.instruments)

    def to_wire(self) -> list[str] | None:
        """The stored list, or ``None`` (JSON null) when absent."""
        items = self.instruments
        return list(items) if self.declared else None


ABSENT = UniverseRef(kind=UniverseKind.ABSENT, _items=(), malformed_type=None)


def classify_universe(cfg: Mapping[str, object]) -> UniverseRef:
    """The stored universe as a state; never raises. For sites that branch on ``kind``."""
    raw = cfg.get(_UNIVERSE_KEY)
    if raw is None:
        return ABSENT
    if not isinstance(raw, (list, tuple)):
        return UniverseRef(
            kind=UniverseKind.MALFORMED, _items=(), malformed_type=type(raw).__name__
        )
    if not all(isinstance(i, str) for i in raw):
        return UniverseRef(
            kind=UniverseKind.MALFORMED_ELEMENTS, _items=(), malformed_type=type(raw).__name__
        )
    return UniverseRef(kind=UniverseKind.DECLARED, _items=tuple(raw), malformed_type=None)


def universe_if_declared(cfg: Mapping[str, object]) -> UniverseRef:
    """The stored universe, or ``ABSENT`` when the key is missing or ``None``; malformed raises."""
    ref = classify_universe(cfg)
    if ref.malformed:
        raise UniverseMalformedError(str(ref.malformed_type))
    return ref


def universe_from_config(cfg: Mapping[str, object]) -> UniverseRef:
    """The stored universe; the key must be present and non-null."""
    ref = universe_if_declared(cfg)
    if ref.kind is UniverseKind.ABSENT:
        raise UniverseAbsentError(_UNIVERSE_KEY)
    return ref


def read_model_universe(cfg: Mapping[str, object], *, context: str) -> list[str] | None:
    """The universe for a list/read-model row; a malformed row is logged and reads as ``None``.

    One corrupt stored record must not 500 a whole listing. Execution paths use
    ``universe_if_declared`` and fail loudly instead.
    """
    ref = classify_universe(cfg)
    if ref.malformed:
        logger.warning(
            "universe_malformed_row",
            extra={"context": context, "offending_type": ref.malformed_type},
        )
        return None
    return ref.to_wire()


def instrument_ids_from_detail(detail: Mapping[str, object]) -> list[str]:
    """A worldview detail's ``instruments`` when non-empty, else its stored universe."""
    instruments = detail.get("instruments")
    if instruments:
        return [stored_text(i) for i in stored_list(instruments)]
    return universe_if_declared(detail).as_list()
