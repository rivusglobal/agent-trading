"""Errors for ``rivus.adapters.nflverse``."""

from __future__ import annotations


class NflverseInjuriesFetchError(OSError):
    """Transport, status, size, or decompression failure downloading nflverse injuries."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class NflverseInjuriesParseError(ValueError):
    """Malformed, missing-column, or invalid-timestamp nflverse injury CSV data."""
