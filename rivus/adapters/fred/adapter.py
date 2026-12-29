"""FredAdapter — macro indicators via FRED REST JSON API (``FRED_API_KEY``)."""

from __future__ import annotations

import functools
import math
import os
from typing import Optional

import requests

from rivus.adapters.local.http import send_without_url_secrets, vendor_key
from rivus.core.infra.log.constant import get_logger
from rivus.core.market_data.bars.ensure.vendor_text import redact_vendor_text
from rivus.core.market_data.fundamentals.constants import (
    ENRICHER_FRED_OBSERVATIONS_LIMIT,
    ENRICHER_FRED_OBSERVATIONS_URL,
    ENRICHER_FRED_SERIES,
    ENRICHER_TIMEOUT_SECONDS,
)
from rivus.core.market_data.fundamentals.vendor_errors import VENDOR_HTTP_ERRORS

logger = get_logger(__name__)

_FRED_MISSING_VALUE_SENTINEL = "."


class FredMacroError(RuntimeError):
    """Raised by ``FredAdapter.get_macro(..., strict=True)`` on missing key or fetch/parse error."""


class FredAdapter:
    """FRED-backed ``MacroProvider`` (macro half only, direct REST JSON)."""

    def __init__(self, timeout: int = ENRICHER_TIMEOUT_SECONDS) -> None:
        self._timeout = timeout

    def get_macro(
        self, as_of_date: Optional[str] = None, *, strict: bool = False
    ) -> dict[str, float]:
        """Fetch macro indicators from FRED (requires ``FRED_API_KEY``).

        When ``strict`` is ``False`` (default), a missing key returns ``{}`` and per-series
        failures log a warning and are omitted. When ``strict`` is ``True``, a missing key or
        any series HTTP/parse failure raises :class:`FredMacroError`.
        """
        api_key = (os.environ.get("FRED_API_KEY") or "").strip()
        if not api_key:
            if strict:
                raise FredMacroError("FRED_API_KEY is not set")
            return {}
        registered_key = vendor_key(api_key)
        base_params: dict[str, str] = {
            "api_key": registered_key,
            "file_type": "json",
            "sort_order": "desc",
            "limit": str(ENRICHER_FRED_OBSERVATIONS_LIMIT),
        }
        if as_of_date is not None:
            # observation_end bounds the period a figure describes; the real-time pair picks the
            # figures FRED had published on that day.
            base_params["observation_end"] = as_of_date
            base_params["realtime_start"] = as_of_date
            base_params["realtime_end"] = as_of_date

        macro: dict[str, float] = {}
        for label, series_id in ENRICHER_FRED_SERIES.items():
            params = {**base_params, "series_id": series_id}
            try:
                response = send_without_url_secrets(
                    functools.partial(
                        requests.get,
                        ENRICHER_FRED_OBSERVATIONS_URL,
                        params=params,
                        timeout=self._timeout,
                    )
                )
                response.raise_for_status()
                latest = _latest_fred_value(response.json(), strict=strict)
                if latest is not None:
                    macro[label] = latest
            except VENDOR_HTTP_ERRORS as exc:
                detail = redact_vendor_text(str(exc))
                logger.warning("FRED series %s (%s) failed: %s", label, series_id, detail)
                if strict:
                    raise FredMacroError(
                        f"FRED series {label} ({series_id}) failed: {detail}"
                    ) from None
        return macro


def _fred_observations(payload: object, *, strict: bool) -> Optional[list[object]]:
    if not isinstance(payload, dict) or not isinstance(payload.get("observations"), list):
        if strict:
            raise ValueError("unexpected FRED payload: missing observations list")
        return None
    return payload["observations"]


def _parse_fred_value(raw: object) -> Optional[float]:
    if isinstance(raw, bool) or raw is None:
        return None
    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped or stripped == _FRED_MISSING_VALUE_SENTINEL:
            return None
        parsed = float(stripped)
    elif isinstance(raw, (int, float)):
        parsed = float(raw)
    else:
        return None
    return round(parsed, 4) if math.isfinite(parsed) else None


def _latest_fred_value(payload: object, *, strict: bool = False) -> Optional[float]:
    """Return the first finite numeric observation from a descending FRED JSON payload."""
    observations = _fred_observations(payload, strict=strict)
    if observations is None:
        return None
    for obs in observations:
        if not isinstance(obs, dict):
            if strict:
                raise ValueError("unexpected FRED observation entry")
            continue
        parsed = _parse_fred_value(obs.get("value"))
        if parsed is not None:
            return parsed
    return None
