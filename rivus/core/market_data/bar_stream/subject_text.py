"""Checks on text that becomes part of a subject or a shard hash."""

from __future__ import annotations

import re

_SURROGATE = re.compile("[\ud800-\udfff]")


def require_encodable(text: str, what: str) -> str:
    """``text`` unchanged if it is a ``str`` that encodes to UTF-8, else ``ValueError``."""
    if type(text) is not str:
        raise ValueError(f"{what} must be a str, got {type(text).__name__}")
    if _SURROGATE.search(text):
        raise ValueError(f"{what} contains a lone surrogate and cannot be encoded")
    return text
