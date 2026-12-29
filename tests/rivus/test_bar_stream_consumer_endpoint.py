import dataclasses

import pytest

from rivus.core.market_data.bar_stream.bar.stream_consumer_endpoint import (
    BarStreamConsumerEndpoint,
)
from rivus.core.market_data.bar_stream.broker.connection_config import NatsConnectionConfig

CA_PEM = "-----BEGIN CERTIFICATE-----\nAAAA\n-----END CERTIFICATE-----\n"
SERVERS = ("tls://192.0.2.4:4222",)

ENDPOINT = BarStreamConsumerEndpoint(
    servers=SERVERS,
    user="consumer",
    ca_secret_name="example-nats-tls-ca",
    stream_name_prefix="BARS_",
    api_prefix="JS.BARS.API",
)


def test_consumer_connects_without_a_password_secret() -> None:
    assert ENDPOINT.connection_config(CA_PEM) == NatsConnectionConfig(
        servers=SERVERS,
        user="consumer",
        password_secret_name=None,
        ca_file=None,
        ca_pem=CA_PEM,
        connect_timeout_seconds=5,
        max_reconnect_attempts=5,
        reconnect_wait_seconds=2,
        api_prefix="JS.BARS.API",
    )
    assert not {f.name for f in dataclasses.fields(ENDPOINT) if "password" in f.name}
    assert ENDPOINT.stream_for_feed(["okx_perp"]) == {"okx_perp": "BARS_OKX_PERP"}


def test_producer_password_secret_name_is_still_validated() -> None:
    def config(password_secret_name: str) -> NatsConnectionConfig:
        return dataclasses.replace(
            ENDPOINT.connection_config(CA_PEM), password_secret_name=password_secret_name
        )

    assert config("rivus/prod/nats_producer_okx_perp").password_secret_name

    with pytest.raises(ValueError, match="not a NATS client account secret"):
        config("rivus/prod/some_other_secret")
