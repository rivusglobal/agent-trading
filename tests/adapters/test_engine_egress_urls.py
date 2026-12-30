"""Unit tests for engine egress URL declarations across perpetual-swap venues."""

from __future__ import annotations

from urllib.parse import urlsplit

import pytest

from rivus.adapters.gate.constant import GATE_FUTURES_USDT_BASE_URL
from rivus.adapters.gate.descriptor import GATE_VENUE_ID
from rivus.adapters.hyperliquid.constant import HYPERLIQUID_INFO_URL
from rivus.adapters.hyperliquid.descriptor import HYPERLIQUID_VENUE_ID
from rivus.adapters.lighter.constant import LIGHTER_API_BASE_URL
from rivus.adapters.lighter.descriptor import LIGHTER_VENUE_ID
from rivus.adapters.local.process.engine_egress_urls import (
    ENGINE_EGRESS_URL_SOURCE,
    venue_urls,
)
from rivus.core.contracts.venue.constant import VenueId


@pytest.mark.parametrize(
    ("venue_id", "expected_url", "expected_host"),
    (
        (HYPERLIQUID_VENUE_ID, HYPERLIQUID_INFO_URL, "api.hyperliquid.xyz"),
        (GATE_VENUE_ID, GATE_FUTURES_USDT_BASE_URL, "api.gateio.ws"),
        (LIGHTER_VENUE_ID, LIGHTER_API_BASE_URL, "mainnet.zklighter.elliot.ai"),
    ),
)
def test_perp_venue_egress_urls_resolve_exact_adapter_hosts(
    venue_id: VenueId,
    expected_url: str,
    expected_host: str,
) -> None:
    resolved = venue_urls(venue_id)
    assert resolved == (expected_url,)
    assert ENGINE_EGRESS_URL_SOURCE.venue_urls(venue_id) == resolved
    assert {urlsplit(url).hostname for url in resolved} == {expected_host}


def test_undeclared_venue_raises_value_error() -> None:
    with pytest.raises(ValueError, match="no egress hosts declared"):
        venue_urls(VenueId("undeclared_venue"))
