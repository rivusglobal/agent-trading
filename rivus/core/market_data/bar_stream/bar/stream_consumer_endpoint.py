"""Where an engine reads the shared bar stream from.

Consumers send no password. The CA is named by the endpoint and resolved at connect time.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping

from rivus.core.market_data.bar_stream.broker.connection_config import NatsConnectionConfig
from rivus.core.market_data.bar_stream.constant import (
    NATS_CONSUMER_CONNECT_TIMEOUT_SECONDS,
    NATS_CONSUMER_MAX_RECONNECT_ATTEMPTS,
    NATS_CONSUMER_RECONNECT_WAIT_SECONDS,
)


@dataclass(frozen=True)
class BarStreamConsumerEndpoint:
    servers: tuple[str, ...]
    user: str
    ca_secret_name: str
    stream_name_prefix: str
    api_prefix: str

    def connection_config(self, ca_pem: str) -> NatsConnectionConfig:
        """``ca_pem`` is the CA secret's PEM text, kept in memory."""
        return NatsConnectionConfig(
            servers=self.servers,
            user=self.user,
            password_secret_name=None,
            ca_file=None,
            ca_pem=ca_pem,
            connect_timeout_seconds=NATS_CONSUMER_CONNECT_TIMEOUT_SECONDS,
            max_reconnect_attempts=NATS_CONSUMER_MAX_RECONNECT_ATTEMPTS,
            reconnect_wait_seconds=NATS_CONSUMER_RECONNECT_WAIT_SECONDS,
            api_prefix=self.api_prefix,
        )

    def stream_for_feed(self, feeds: Iterable[str]) -> Mapping[str, str]:
        """The Terraform naming: feed ``<feed>`` lives in stream ``BARS_<FEED>``."""
        return {feed: f"{self.stream_name_prefix}{feed.upper()}" for feed in feeds}
