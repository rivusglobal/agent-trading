"""Small value types and enums of ``rivus.core.infra.storage``."""

from dataclasses import dataclass
from typing import TypedDict


@dataclass(frozen=True)
class TextPrefilter:
    """Keep rows whose body text holds one of ``values``.

    ``updated_since``, in the stored ``updated_at`` text form, first drops every row last written
    before it, so that row's body is never read.
    """

    values: tuple[str, ...]
    updated_since: str | None = None


class PrefixRow(TypedDict):
    """One row of a prefix listing: its logical key and stored body text."""

    key: str
    content: str
    content_type: str


class ProjectedRow(TypedDict):
    """One row of a field-projected prefix listing: only the projected fields, already parsed."""

    key: str
    content: dict[str, object]


class CounterRow(TypedDict):
    key: str
    value: int
