"""Regression tests for PolymarketSpecDiscovery HTTP session validation boundary."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

from rivus.adapters.local.storage.local_backend import LocalStorageBackend
from rivus.adapters.polymarket.discovery.spec_discovery import PolymarketSpecDiscovery
from rivus.core.prediction_markets.contracts.prediction_contract_spec import PredictionContractSpec
from rivus.core.prediction_markets.contracts.types import PredictionContractSubtype

_UTC = timezone.utc


class _ReadOnlyStorageBackend(LocalStorageBackend):
    def write_bytes(self, key: str, data: bytes) -> None:
        raise PermissionError(f"read-only durable storage: {key}")

    def write_bytes_if_match(self, key: str, data: bytes, expected_version: str) -> str:
        raise PermissionError(f"read-only durable storage: {key}")


def _sample_spec() -> PredictionContractSpec:
    return PredictionContractSpec(
        instrument_id="polymarket:event:nfl-super-bowl-2026",
        venue="polymarket",
        condition_id="0x" + "3c" * 32,
        yes_token_id="111111",
        no_token_id="222222",
        underlying="NFL",
        strike_usd=None,
        expiry=datetime(2999, 1, 1, tzinfo=_UTC),
        contract_subtype=PredictionContractSubtype.GENERIC_EVENT,
        slug="nfl-super-bowl-2026",
        market_start=datetime(2026, 12, 1, 0, 0, tzinfo=_UTC),
    )


def test_load_allows_mocked_keyset_with_null_session_and_readonly_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mocking ``_fetch_gamma_keyset`` works even when ``_client._session`` is None."""
    discovery = PolymarketSpecDiscovery(
        client=cast(Any, SimpleNamespace(is_connected=True, _session=None)),
        storage_backend=_ReadOnlyStorageBackend(root_dir=tmp_path / "durable"),
        config=cast(Any, SimpleNamespace(include_closed=False, max_markets=10, cache_ttl_hours=1)),
        seed_path=tmp_path / "seed.json",
        hot_root=tmp_path / "hot",
    )
    spec = _sample_spec()
    monkeypatch.setattr(discovery, "_fetch_gamma_keyset", lambda **_: [{}])
    monkeypatch.setattr(discovery, "_admit", lambda _raw: spec)

    assert discovery.load() == [spec]


def test_try_load_from_api_requires_http_session_at_gamma_fetch(tmp_path: Path) -> None:
    """An unmocked Gamma fetch still fails loud when a connected client has no HTTP session."""
    discovery = PolymarketSpecDiscovery(
        client=cast(Any, SimpleNamespace(is_connected=True, _session=None)),
        storage_backend=_ReadOnlyStorageBackend(root_dir=tmp_path / "durable"),
        config=cast(Any, SimpleNamespace(include_closed=False, max_markets=10, cache_ttl_hours=1)),
        seed_path=tmp_path / "seed.json",
        hot_root=tmp_path / "hot",
    )

    with pytest.raises(RuntimeError, match="HTTP session is None"):
        discovery._try_load_from_api()
