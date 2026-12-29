"""GNewsAdapter queries crypto news for every crypto asset class."""

from __future__ import annotations

import sys
from types import ModuleType

import pytest

from rivus.adapters.gnews.adapter import GNewsAdapter


@pytest.mark.parametrize(
    ("symbol", "asset_class", "expected_query"),
    [
        ("BTC", "crypto", "BTC crypto"),
        ("BTC", "crypto_spot", "BTC crypto"),
        ("BTC", "crypto_perp", "BTC crypto"),
        ("AAPL", "stock", "AAPL stock"),
    ],
)
def test_gnews_query_uses_crypto_for_every_crypto_class(
    monkeypatch: pytest.MonkeyPatch, symbol: str, asset_class: str, expected_query: str
) -> None:
    queries: list[str] = []

    class _FakeGNews:
        def __init__(self, **kwargs: object) -> None:
            pass

        def get_news(self, query: str) -> list[dict[str, object]]:
            queries.append(query)
            return [{"title": "t", "published date": "d", "publisher": {"title": "p"}, "url": "u"}]

    fake_module = ModuleType("gnews")
    monkeypatch.setattr(fake_module, "GNews", _FakeGNews, raising=False)
    monkeypatch.setitem(sys.modules, "gnews", fake_module)

    articles = GNewsAdapter().get_news(symbol, asset_class)

    assert queries == [expected_query]
    assert articles == [{"title": "t", "published": "d", "source": "p", "url": "u"}]
