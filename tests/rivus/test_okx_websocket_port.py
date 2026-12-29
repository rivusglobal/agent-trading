"""OKX retired WebSocket port 8443; engines reach OKX on 443 only."""

from urllib.parse import urlsplit

from rivus.adapters.okx.client import OKXClient


def test_the_default_okx_websocket_is_on_443() -> None:
    url = urlsplit(OKXClient.DEFAULT_WEBSOCKET_URL)
    assert (url.scheme, url.hostname, url.port or 443, url.path) == (
        "wss",
        "ws.okx.com",
        443,
        "/ws/v5/public",
    )
