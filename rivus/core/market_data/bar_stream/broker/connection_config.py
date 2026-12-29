"""Where and how to reach the shared bar stream broker.

References only: ``password_secret_name`` names the Key Vault secret holding a producer's account
password; ``None`` connects without credentials (consumers, whose ``user`` only names the
inbox). The CA bundle that verifies the server
certificate is ``ca_file`` (a path) or ``ca_pem`` (the PEM text, held in memory only: a consumer
in a process that shares a temp directory with untrusted code must not write it down). The password
value is resolved at connect
time and never stored on, or printed by, this object. TLS is required; the only way to a
plaintext ``nats://`` server is the explicit ``plaintext_for_tests`` flag, which no
production path sets.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from urllib.parse import urlsplit

from rivus.core.market_data.bar_stream.constant import (
    NATS_API_PREFIX_PATTERN,
    NATS_PASSWORD_SECRET_NAME_PATTERN,
    NATS_PLAINTEXT_URL_SCHEME,
    NATS_TLS_URL_SCHEME,
)


@dataclass(frozen=True)
class NatsConnectionConfig:
    servers: tuple[str, ...]
    user: str
    password_secret_name: str | None
    ca_file: str | None
    connect_timeout_seconds: int
    max_reconnect_attempts: int
    reconnect_wait_seconds: int
    api_prefix: str
    plaintext_for_tests: bool = False
    ca_pem: str | None = None

    @property
    def connect_deadline_seconds(self) -> int:
        """Upper bound on the initial connect: every server, every allowed attempt.

        nats-py can hang in SSL shutdown far past ``connect_timeout``.
        """
        attempts = (self.max_reconnect_attempts + 1) * len(self.servers)
        return attempts * (self.connect_timeout_seconds + self.reconnect_wait_seconds)

    def __post_init__(self) -> None:
        self._check_servers()
        self._check_ca()
        self._check_credentials()
        self._check_bounds()

    def _check_servers(self) -> None:
        if not self.servers:
            raise ValueError("NatsConnectionConfig needs at least one server")
        scheme = NATS_PLAINTEXT_URL_SCHEME if self.plaintext_for_tests else NATS_TLS_URL_SCHEME
        for server in self.servers:
            if not server.startswith(scheme):
                raise ValueError(f"NATS server {server!r} must start with {scheme!r}")
            if "@" in server:
                raise ValueError(
                    "NATS server URLs carry no userinfo; credentials come from secrets"
                )
            parts = urlsplit(server)
            if (
                any(ch.isspace() for ch in server)
                or not parts.hostname
                or parts.port is None
                or parts.path
                or parts.query
                or parts.fragment
            ):
                raise ValueError(f"NATS server {server!r} must be scheme://host:port")

    def _check_ca(self) -> None:
        if self.plaintext_for_tests:
            if self.ca_file is not None or self.ca_pem is not None:
                raise ValueError("a CA is meaningless with plaintext_for_tests")
        elif bool(self.ca_file) == bool(self.ca_pem):
            raise ValueError(
                "exactly one of ca_file or ca_pem is required: the server certificate "
                "must be verified"
            )

    def _check_credentials(self) -> None:
        if not self.user:
            raise ValueError("user is required")
        if self.password_secret_name is not None and not re.fullmatch(
            NATS_PASSWORD_SECRET_NAME_PATTERN, self.password_secret_name
        ):
            raise ValueError(
                f"password_secret_name {self.password_secret_name!r} is not a NATS client "
                "account secret (rivus/{env}/nats_producer_<feed> or nats_consumer)"
            )
        if not re.fullmatch(NATS_API_PREFIX_PATTERN, self.api_prefix):
            raise ValueError(
                "api_prefix must be dot-separated literal tokens "
                "(JS.BARS.API in the account-separated layout, $JS.API on a single-account broker)"
            )

    def _check_bounds(self) -> None:
        if self.connect_timeout_seconds < 1:
            raise ValueError("connect_timeout_seconds must be at least 1")
        if self.max_reconnect_attempts < 1:
            raise ValueError("max_reconnect_attempts must be at least 1 (reconnect is bounded)")
        if self.reconnect_wait_seconds < 1:
            raise ValueError("reconnect_wait_seconds must be at least 1")
