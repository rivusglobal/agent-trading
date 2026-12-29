"""The one way a symbol enters a Tiingo URL path."""

from __future__ import annotations

from urllib.parse import quote

from rivus.core.market_data.bars.sources.us_equity_bar_source import US_EQUITY_SYMBOL


def symbol_url(template: str, symbol: str) -> str:
    """``template`` with ``{symbol}`` filled; a value that is not a ticker is refused."""
    if US_EQUITY_SYMBOL.fullmatch(symbol) is None:
        raise ValueError(f"not a US equity symbol: {symbol!r}")
    return template.format(symbol=quote(symbol, safe=""))
