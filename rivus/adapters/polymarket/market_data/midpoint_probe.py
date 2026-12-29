"""Single-attempt CLOB ``/midpoint`` liveness probe for one subscribed token.

Used by the feed-silence classifier. The Data API ``/trades`` endpoint cannot serve that role: it
conflates a quiet market with a dead venue. ``/midpoint`` answers "is the venue still quoting the
book we subscribed to?": a quoting venue plus a silent websocket is OUR problem (reconnect); a
venue with no book to quote is a platform freeze (alert, do not reconnect).

Single attempt, short timeout, own ``requests.Session``: it runs on the monitor's poll thread and
must never stall it near its own cadence.
"""

from __future__ import annotations

from typing import Final, Optional

import requests

from rivus.core.prediction_markets.data.errors import MidpointUnavailableError

POLYMARKET_CLOB_API_URL: Final = "https://clob.polymarket.com"

# Short — must stay well under the monitor's own poll cadence so a hung probe
# cannot visibly delay the next heartbeat by more than one interval.
DEFAULT_MIDPOINT_PROBE_TIMEOUT_SECONDS: Final[float] = 10.0


class PolymarketClobMidpointProbe:
    """Single-attempt ``/midpoint`` check against the public CLOB REST API."""

    def __init__(
        self,
        *,
        session: Optional[requests.Session] = None,
        rest_base: str = POLYMARKET_CLOB_API_URL,
        timeout_seconds: float = DEFAULT_MIDPOINT_PROBE_TIMEOUT_SECONDS,
    ) -> None:
        self._session = session if session is not None else requests.Session()
        self._rest_base = rest_base
        self._timeout_seconds = timeout_seconds

    def midpoint(self, token_id: str) -> Optional[float]:
        """Return the CLOB midpoint for ``token_id``, or ``None`` if it has no book.

        ``None`` is a real answer, not a fallback: the CLOB responded and told
        us it holds no priceable book for this token, which is exactly the
        platform-freeze signal the classifier needs.

        Raises ``MidpointUnavailableError`` on anything that
        leaves freshness undetermined — transport failure, timeout, non-200
        status, invalid JSON, a non-object payload, or a
        non-numeric ``mid``. The caller treats a raise as "cannot tell", never
        as a verdict.
        """
        try:
            response = self._session.get(
                f"{self._rest_base}/midpoint",
                params={"token_id": token_id},
                timeout=self._timeout_seconds,
            )
        except requests.exceptions.RequestException as exc:
            raise MidpointUnavailableError(
                f"Polymarket CLOB midpoint probe transport failure for token {token_id!r}: {exc}"
            ) from exc

        if response.status_code != 200:
            raise MidpointUnavailableError(
                f"Polymarket CLOB midpoint probe got HTTP {response.status_code} "
                f"for token {token_id!r}"
            )

        try:
            payload = response.json()
        except ValueError as exc:
            raise MidpointUnavailableError(
                f"Polymarket CLOB midpoint probe got invalid JSON for token {token_id!r}"
            ) from exc

        if not isinstance(payload, dict):
            raise MidpointUnavailableError(
                f"Polymarket CLOB midpoint probe got a non-object payload for "
                f"token {token_id!r}: {type(payload).__name__}"
            )
        if "mid" not in payload:
            return None
        try:
            return float(payload["mid"])
        except (TypeError, ValueError) as exc:
            raise MidpointUnavailableError(
                f"Polymarket CLOB midpoint probe got a non-numeric mid for "
                f"token {token_id!r}: {payload['mid']!r}"
            ) from exc
