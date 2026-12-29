"""An in-memory ``TradingRecordBackend`` with the store's conditional-write semantics."""

from __future__ import annotations

import copy
from collections.abc import Mapping
from typing import cast

from rivus.core.infra.storage.json_value import JsonValue


class TradingRecordRows:
    def __init__(self) -> None:
        self.rows: dict[str, JsonValue] = {}

    def read(self, key: str) -> JsonValue:
        return copy.deepcopy(self.rows.get(key))

    def write(self, key: str, data: object) -> None:
        self.rows[key] = cast(JsonValue, copy.deepcopy(data))

    def write_if_absent_with_attrs(
        self, key: str, data: object, extra_attrs: Mapping[str, str | int]
    ) -> bool:
        if key in self.rows:
            return False
        self.write(key, data)
        return True

    def conditional_replace_json(
        self,
        key: str,
        data: Mapping[str, object],
        extra_attrs: dict[str, str],
        expected_fields: Mapping[str, object],
    ) -> bool:
        current = self.rows.get(key)
        if not isinstance(current, dict) or any(
            current.get(field) != value for field, value in expected_fields.items()
        ):
            return False
        self.write(key, data)
        return True
