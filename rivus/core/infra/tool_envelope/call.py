"""The single in-process boundary for calling an MCP tool function.

Tools return a serialized envelope; :func:`call_tool` is the one way to call one and
:func:`parse_tool_envelope` (over ``adapter.envelope_data``) the one parser,
enforced by ``tests/architecture/test_tool_envelope_callers.py``. No ``or {}`` on ``data``:
an envelope without it raises.
"""

from __future__ import annotations

import json
from typing import Callable

from rivus.core.infra.tool_envelope.adapter import ToolError, envelope_data
from rivus.core.infra.wire_adapter import JsonObject

__all__ = ["ToolError", "call_tool", "envelope_data", "parse_tool_envelope"]


def parse_tool_envelope(raw: str) -> JsonObject:
    """Parse a serialized tool envelope into its ``data`` object.

    Raises :class:`ToolError` on ``ok: false`` and :class:`ValueError` on any
    envelope that does not match the contract (not a JSON object, missing
    ``ok``, or a success envelope whose ``data`` is missing or not an object).
    """
    return envelope_data(json.loads(raw))


def call_tool(tool: Callable[..., str], /, **kwargs: object) -> JsonObject:
    """Call an MCP tool function in-process and return its envelope ``data``."""
    return parse_tool_envelope(tool(**kwargs))
