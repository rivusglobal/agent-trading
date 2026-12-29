"""Gamma serves every live btc-updown-15m market with a conditionId ending in zeros, and the
CLOB accepts orders on it; discovery must admit such a market, not treat the zero tail as a
placeholder."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal

from rivus.adapters.polymarket.discovery import spec_discovery as psd

_END = (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat()


def _raw(condition_id: str) -> dict:
    return {
        "conditionId": condition_id,
        "question": "Bitcoin Up or Down - 15 minute",
        "slug": "btc-updown-15m-1782725400",
        "clobTokenIds": '["1", "2"]',
        "endDate": _END,
        "active": True,
    }


def _disc():
    disc = psd.PolymarketSpecDiscovery.__new__(psd.PolymarketSpecDiscovery)
    disc._config = psd.SpecDiscoveryConfig(include_closed=False, min_volume_usd=Decimal(0))
    return disc


def test_zero_tail_condition_id_is_admitted() -> None:
    assert _disc()._filter_market(_raw("0x" + "ab" * 2 + "0" * 60))


def test_real_condition_id_is_admitted() -> None:
    assert _disc()._filter_market(_raw("0x" + "9f3c" * 16))
