"""Errors of ``rivus.core.infra.failures``."""

from __future__ import annotations


class CapturedCauseError(Exception):
    """Carries only the sanitized ``error_type`` and ``frame`` of a captured failure."""

    def __init__(self, error_type: str, frame: str) -> None:
        self.error_type = error_type
        self.frame = frame
        super().__init__(f"{error_type} at {frame}" if frame else error_type)
