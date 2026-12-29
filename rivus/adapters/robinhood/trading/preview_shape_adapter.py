"""The SHAPE of a Robinhood ``review_equity_order`` answer: field names and types, plus the value of
the value of a field named exactly like a time in force and nothing else.

The submitter sends only when the preview states the proposal's time in force, and the repo has no
recording of what a preview looks like. This reduces one answer to what a person can check and a
test can pin, without account numbers, tokens, prices or any other value: values are never kept
except a short token under a name that looks like a time in force.
"""

import re
from dataclasses import dataclass, field

from rivus.adapters.robinhood.trading.constant import (
    ROBINHOOD_PREVIEW_TIME_IN_FORCE_FIELD_NAMES,
    VENUE_PREVIEW_KNOWN_FIELD_NAMES,
    VENUE_PREVIEW_SHAPE_MAX_DEPTH,
    VENUE_PREVIEW_TOKEN_PATTERN,
)
from rivus.core.infra.storage.json_value import JsonValue


@dataclass
class RobinhoodPreviewShapeCollector:
    fields: set[str] = field(default_factory=set)
    time_in_force: dict[str, str] = field(default_factory=dict)


_TOKEN = re.compile(VENUE_PREVIEW_TOKEN_PATTERN)
_REDACTED_NAME = "<key>"
_NOT_A_TOKEN = "<not a short token>"
_TOO_DEEP = "<too deep>"
_ROOT = "<root>"


@dataclass(frozen=True)
class RobinhoodPreviewShape:
    fields: tuple[str, ...]
    time_in_force: tuple[tuple[str, str], ...]

    @classmethod
    def of(cls, preview: JsonValue) -> "RobinhoodPreviewShape":
        collected = RobinhoodPreviewShapeCollector()
        _walk(preview, "", "", 0, collected)
        return cls(tuple(sorted(collected.fields)), tuple(sorted(collected.time_in_force.items())))


def _walk(
    value: JsonValue, path: str, name: str, depth: int, collected: RobinhoodPreviewShapeCollector
) -> None:
    # why: the preview is untyped JSON from the broker; this is its boundary adapter
    fields, time_in_force = collected.fields, collected.time_in_force
    label = path or _ROOT
    if depth > VENUE_PREVIEW_SHAPE_MAX_DEPTH:
        fields.add(f"{label}:{_TOO_DEEP}")
        return
    if isinstance(value, dict):
        fields.add(f"{label}:dict")
        for key, item in value.items():
            child_name = key if key in VENUE_PREVIEW_KNOWN_FIELD_NAMES else _REDACTED_NAME
            child = f"{path}.{child_name}" if path else child_name
            _walk(item, child, child_name, depth + 1, collected)
        return
    if isinstance(value, list):
        fields.add(f"{label}:list")
        for item in value:
            _walk(item, f"{path}[]", name, depth + 1, collected)
        return
    fields.add(f"{label}:{type(value).__name__}")
    if name in ROBINHOOD_PREVIEW_TIME_IN_FORCE_FIELD_NAMES:
        if isinstance(value, str):
            time_in_force[label] = value if _TOKEN.fullmatch(value) else _NOT_A_TOKEN
        else:
            time_in_force[label] = f"<{type(value).__name__}>"
