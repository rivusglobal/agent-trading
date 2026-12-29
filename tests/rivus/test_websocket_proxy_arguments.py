"""What the market-data websocket is asked to run with, with and without ``HTTPS_PROXY``."""

from __future__ import annotations

import inspect
from collections.abc import Callable

import pytest
import websocket

from rivus.adapters.binance.client import BinanceClient
from rivus.adapters.okx.client import OKXClient

_PROXY_ARGS = ("ping_interval", "http_proxy_host", "http_proxy_port", "proxy_type")


class _RecordingSocket:
    def __init__(self) -> None:
        self.runs: list[dict[str, object]] = []

    def run_forever(self, *args: object, **kwargs: object) -> bool:
        # What the real library would act on: the call bound over its own defaults.
        signature = inspect.signature(websocket.WebSocketApp.run_forever)
        bound = signature.bind(None, *args, **kwargs)
        bound.apply_defaults()
        self.runs.append(dict(bound.arguments))
        return False


_Build = Callable[[_RecordingSocket], BinanceClient | OKXClient]


def _binance(socket: _RecordingSocket) -> BinanceClient:
    client = object.__new__(BinanceClient)
    client._ws = socket
    return client


def _okx(socket: _RecordingSocket) -> OKXClient:
    client = object.__new__(OKXClient)
    client._ws = socket
    client._websocket_url = OKXClient.DEFAULT_WEBSOCKET_URL
    return client


_CLIENTS = pytest.mark.parametrize("build", [_binance, _okx])


@pytest.fixture(autouse=True)
def _no_proxy_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("HTTPS_PROXY", "https_proxy"):
        monkeypatch.delenv(name, raising=False)


@_CLIENTS
def test_without_a_proxy_the_socket_gets_no_proxy(build: _Build) -> None:
    socket = _RecordingSocket()
    build(socket)._run_websocket()
    (run,) = socket.runs
    assert {name: run[name] for name in _PROXY_ARGS} == {
        "ping_interval": 0,
        "http_proxy_host": None,
        "http_proxy_port": None,
        "proxy_type": None,
    }


@_CLIENTS
@pytest.mark.parametrize("variable", ["HTTPS_PROXY", "https_proxy"])
def test_with_a_proxy_the_socket_is_sent_through_it(
    build: _Build, variable: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(variable, "http://egress.internal:3128")
    socket = _RecordingSocket()
    build(socket)._run_websocket()
    (run,) = socket.runs
    assert {name: run[name] for name in _PROXY_ARGS} == {
        "ping_interval": 0,
        "http_proxy_host": "egress.internal",
        "http_proxy_port": 3128,
        "proxy_type": "http",
    }


@_CLIENTS
@pytest.mark.parametrize("proxy_url", ["http://egress.internal", "egress.internal:3128"])
def test_a_malformed_proxy_never_connects_directly(
    build: _Build, proxy_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HTTPS_PROXY", proxy_url)
    socket = _RecordingSocket()
    with pytest.raises(ValueError, match="does not parse to a host and port"):
        build(socket)._run_websocket()
    assert socket.runs == []
