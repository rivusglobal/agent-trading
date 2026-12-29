"""Binance instrument-id parsing, shared by the client and the webhook ticker mapping."""

from __future__ import annotations

from rivus.adapters.binance.descriptor import BINANCE_SPOT_PREFIX, BINANCE_USD_M_FUTURES_PREFIXES


def parse_binance_instrument_id(instrument_id: str) -> tuple[str, str]:
    """Parse ``binance_*:SYMBOL`` into ``(prefix, native Binance symbol)``.

    Same contract the WebSocket/REST client uses — webhook tickers must not
    invent a second splitter.
    """
    if ":" not in instrument_id:
        raise ValueError(
            f"Invalid Binance instrument format: {instrument_id}. "
            "Must be 'binance_spot:SYMBOL' or 'binance_um:SYMBOL'"
        )
    prefix, symbol = instrument_id.split(":", 1)
    if prefix != BINANCE_SPOT_PREFIX and prefix not in BINANCE_USD_M_FUTURES_PREFIXES:
        raise ValueError(
            f"Invalid Binance instrument prefix: {prefix}. "
            "Valid prefixes: binance_spot, binance_um, binance_perp"
        )
    if not symbol or "-" in symbol or "/" in symbol:
        raise ValueError(
            f"Invalid Binance symbol: {symbol!r}. Use native Binance format "
            "without separators, e.g. 'BTCUSDT'."
        )
    return prefix, symbol.upper()
