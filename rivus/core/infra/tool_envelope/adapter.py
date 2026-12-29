"""The one reader of a decoded MCP tool envelope (``{ok, schema_version, data|error}``),
usable without the Product MCP surface. No ``or {}`` on ``data``: an envelope without
it is malformed and raises.
"""

from __future__ import annotations


class ToolEnvelopeShapeError(ValueError):
    """A tool result is not a standard envelope with the documented fields."""


class ToolError(Exception):
    """An MCP tool returned ``ok: false``."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        retryable: bool,
        catalog_code: str | None = None,
        details: dict[str, object] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.retryable = retryable
        self.catalog_code = catalog_code
        self.details = details

    def __str__(self) -> str:
        return self.message


def envelope_data(envelope: object) -> dict[str, object]:
    """Return the ``data`` object of an ALREADY-DECODED tool envelope.

    Raises :class:`ToolError` on ``ok: false`` and :class:`ValueError` on any
    envelope that does not match the contract (not a JSON object, missing
    ``ok``, or a success envelope whose ``data`` is missing or not an object).
    """
    if not isinstance(envelope, dict):
        raise ToolEnvelopeShapeError(
            f"tool envelope is not a JSON object: {type(envelope).__name__}"
        )
    if "ok" not in envelope:
        raise ValueError("tool envelope has no 'ok' field — not a tool envelope")
    if envelope["ok"] is False:
        error = envelope.get("error")
        if not isinstance(error, dict):
            raise ValueError("tool error envelope has no 'error' object")
        raise ToolError(
            str(error.get("code") or ""),
            str(error.get("message") or ""),
            retryable=bool(error.get("retryable")),
            catalog_code=error.get("catalog_code"),
            details=error.get("details"),
        )
    data = envelope.get("data")
    if not isinstance(data, dict):
        raise ToolEnvelopeShapeError(
            "tool success envelope has no 'data' object "
            f"(got {type(data).__name__}) — contracts.ok_envelope always writes one"
        )
    return data
