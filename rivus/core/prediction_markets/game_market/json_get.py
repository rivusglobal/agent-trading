"""The injected JSON GET the game-market fetchers call."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Protocol

from rivus.core.infra.storage.json_value import JsonValue


class JsonGet(Protocol):
    """``bounded_json_get`` in production; recorded real responses in tests."""

    def __call__(
        self, url: str, params: Mapping[str, str]
    ) -> dict[str, JsonValue] | list[JsonValue]: ...


class JsonGetPairs(Protocol):
    """Repeated-key query form (``bounded_json_get_pairs`` in production)."""

    def __call__(
        self, url: str, params: Sequence[tuple[str, str]], /
    ) -> dict[str, JsonValue] | list[JsonValue]: ...
