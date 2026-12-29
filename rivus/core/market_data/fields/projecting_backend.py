"""A storage backend that applies a ``FieldProjection`` server-side."""

from collections.abc import Mapping
from typing import Protocol, runtime_checkable

from rivus.core.infra.storage.types import ProjectedRow, TextPrefilter
from rivus.core.market_data.fields.projection import FieldProjection


@runtime_checkable
class FieldProjectingBackend(Protocol):
    def query_prefix_fields(
        self,
        prefix: str,
        projection: FieldProjection,
        *,
        key_suffix: str | None = None,
        string_equals: Mapping[str, str] | None = None,
        text_contains: TextPrefilter | None = None,
    ) -> list[ProjectedRow]: ...  # stored JSON rows
