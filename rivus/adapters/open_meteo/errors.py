"""Errors for ``rivus.adapters.open_meteo``."""

from __future__ import annotations


class OpenMeteoForecastError(RuntimeError):
    """Base error for Open-Meteo Previous Runs NFL forecast ingestion."""


class OpenMeteoFetchError(OpenMeteoForecastError):
    """Transport, HTTP status, size, or URL failure fetching Open-Meteo forecasts."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class OpenMeteoParseError(OpenMeteoForecastError):
    """Malformed payload, unit mismatch, missing hour, or PIT violation in Open-Meteo data."""
