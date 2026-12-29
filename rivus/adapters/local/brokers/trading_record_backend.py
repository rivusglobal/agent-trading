"""The per-user store surface the trading-authorization store depends on."""

from collections.abc import Mapping
from typing import Protocol

from rivus.core.infra.storage.json_value import JsonValue


class TradingRecordBackend(Protocol):
    def read(self, key: str) -> JsonValue: ...

    def write(self, key: str, data: object) -> None: ...

    def write_if_absent_with_attrs(
        self, key: str, data: object, extra_attrs: Mapping[str, str | int]
    ) -> bool: ...

    def conditional_replace_json(
        self,
        key: str,
        data: Mapping[str, object],
        extra_attrs: dict[str, str],
        expected_fields: Mapping[str, object],
    ) -> bool: ...
