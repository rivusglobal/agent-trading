"""One connection test verdict, a fixed user-safe sentence and the venue's known error phrases."""

from __future__ import annotations

import html
import unicodedata
import urllib.parse
from collections.abc import Callable
from dataclasses import dataclass

from rivus.core.trading.brokers.types import ConnectionTestStatus
from rivus.core.trading.live.venue_connection import VenueConnection


@dataclass(frozen=True)
class ConnectionTestResult:
    status: ConnectionTestStatus
    detail: str
    venue_error: str | None = None


# Known venue messages. The card shows only these phrases (as written here), never the venue's
# own free text, so no credential, signature or address can ride along however it is encoded.
KNOWN_VENUE_PHRASES = (
    "Unauthorized/Invalid api key",
    "Invalid api key",
    "Could not derive api key",
    "Could not create api key",
    "Invalid L1 Request headers",
    "L2 AUTH NOT AVAILABLE",
    "Invalid signature",
    "Invalid timestamp",
    "Unauthorized",
    "Forbidden",
    "Too many requests",
    "Trading restricted in your region",
    "Service unavailable",
    "IP not in whitelist",
    "not included in your API key's IP whitelist",
    "Invalid OK-ACCESS-KEY",
    "Invalid OK-ACCESS-PASSPHRASE",
    "Invalid OK-ACCESS-TIMESTAMP",
    "Invalid Sign",
    "Request timestamp expired",
)
_VENUE_TEXT_FIELDS = ("error", "message")


def _normal(text: str) -> str:
    """Case, width, escape and percent-encoding folded so a phrase is found however it was sent."""
    text = unicodedata.normalize("NFKC", html.unescape(text))
    for _ in range(3):
        text = urllib.parse.unquote(text)
    return text.casefold()


def scrub_venue_text(text: str) -> str:
    """The known phrases in the venue's text, joined by ``; `` (one inside another is dropped)."""
    folded = _normal(text)
    found = [p for p in KNOWN_VENUE_PHRASES if p.casefold() in folded]
    return "; ".join(
        p for p in found if not any(p != q and p.casefold() in q.casefold() for q in found)
    )


def venue_error_line(status_code: int, body: object) -> str:
    """``HTTP <status>`` plus the known phrases in the body's ``error`` or ``message`` field."""
    text = ""
    if isinstance(body, dict):
        text = next((v for f in _VENUE_TEXT_FIELDS if isinstance(v := body.get(f), str)), "")
    phrases = scrub_venue_text(text)
    return f"HTTP {status_code}: {phrases}" if phrases else f"HTTP {status_code}"


def unreachable(
    name: str, reason: str | None = None, venue_error: str | None = None
) -> ConnectionTestResult:
    why = f" ({reason})" if reason else ""
    return ConnectionTestResult(
        ConnectionTestStatus.UNREACHABLE,
        f"Could not check {name}{why}. Try again.",
        venue_error,
    )


@dataclass(frozen=True)
class VenueConnectionProbes:
    """The venue probes the entry point supplies; each takes stored credential values."""

    coinbase: Callable[[str, str], ConnectionTestResult]
    coinbase_oauth: Callable[[str], ConnectionTestResult]
    polymarket_us: Callable[[str, str], ConnectionTestResult]
    polymarket: Callable[
        [str | None, str | None, str | None, str, VenueConnection | None], ConnectionTestResult
    ]
