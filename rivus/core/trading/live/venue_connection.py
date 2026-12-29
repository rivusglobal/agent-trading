"""A custom connection for a venue, supplied by an optional installed extension.

Without one, venue clients connect directly and report what the venue answers.

The extension is loaded on first use, which is when the config field list is imported, so every
process that can read a stored configuration has it. A private module that is present but cannot be
imported stops the process; it is never skipped.
"""

from __future__ import annotations

import importlib
import importlib.util
import sys
from collections.abc import Mapping
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    import requests

    from rivus.core.infra.config.rivus_config import RivusConfig


class VenueConnection(Protocol):
    """One venue's custom connection, as its clients apply it."""

    @property
    def label(self) -> str:
        """How a user-facing message names what did not answer."""
        ...

    def apply_to(self, session: "requests.Session") -> "requests.Session": ...

    def proxy_url(self) -> str: ...

    def proxy_authorization_header(self) -> str: ...


class VenueConnectionExtension(Protocol):
    """What an installed extension adds: its config settings and their rules."""

    @property
    def setting_defaults(self) -> Mapping[str, str]:
        """Config keys the extension owns, each with the value saved when a record has none."""
        ...

    def parse_setting(self, key: str, value: object) -> str: ...

    def setting_errors(self, config: "RivusConfig", stamp_error: str | None) -> list[str]: ...

    def note_feed_host(self, host: str, environ: Mapping[str, str]) -> None: ...


def through(connection: VenueConnection | None, session: "requests.Session") -> "requests.Session":
    """``session`` on the venue's custom connection, or direct when there is none. A signed request
    takes no proxy, ``.netrc`` or CA setting from the environment either way."""
    if connection is None:
        session.trust_env = False
        return session
    return connection.apply_to(session)


def installed_extension() -> VenueConnectionExtension | None:
    private = sys.modules.get("rivus.core.trading.live.private_venue_connection")
    if private is None:
        # Literal names, so static import guards follow this edge into the extension.
        if importlib.util.find_spec("rivus.core.trading.live.private_venue_connection") is None:
            return None
        private = importlib.import_module("rivus.core.trading.live.private_venue_connection")
    extension: VenueConnectionExtension = private.EXTENSION
    if not extension:
        raise ImportError("the private venue connection module has no EXTENSION")
    return extension


def setting_defaults() -> Mapping[str, str]:
    extension = installed_extension()
    return {} if extension is None else extension.setting_defaults
