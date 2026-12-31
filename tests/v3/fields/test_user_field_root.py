"""Tests for per-user private field root resolution and FieldStore isolation."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest

from rivus.core.market_data.catalog.field_definition import FieldDefinition
from rivus.core.market_data.fields.constant import UNBOUNDED_CARRY
from rivus.core.market_data.fields.errors import FieldCoverageError
from rivus.core.market_data.fields.field.store import (
    FieldStore,
    FieldStoreLocation,
    canonical_field_root,
    user_field_root,
)
from rivus.core.market_data.fields.field.types import FieldCadence, FieldObservation
from rivus.core.market_data.fields.types import AlignmentPolicy

_FIELD = "test_private_metric"
_DEFS = {
    _FIELD: FieldDefinition(
        name=_FIELD,
        cadence=FieldCadence.DAILY,
        alignment_policy=AlignmentPolicy.FFILL,
        carry=UNBOUNDED_CARRY,
        description="Test private metric.",
    )
}
_TS = datetime(2026, 1, 15, 20, 0, tzinfo=timezone.utc)


def test_user_field_root_encodes_user_id_under_user_fields_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RIVUS_DATA_ROOT", str(tmp_path))

    root = user_field_root("alice@example.com")

    assert root == tmp_path / "rivus-database" / "user_fields" / "alice%40example.com"
    assert root.resolve() != canonical_field_root().resolve()
    assert (
        user_field_root("auth0|alice-tenant")
        == tmp_path / "rivus-database" / "user_fields" / "auth0|alice-tenant"
    )
    assert (
        user_field_root("alice+tag@example.com")
        == tmp_path / "rivus-database" / "user_fields" / "alice+tag%40example.com"
    )


@pytest.mark.parametrize(
    "bad_user_id",
    [
        "",
        "   ",
        " alice",
        "alice ",
        ".",
        "..",
        "../bob",
        "alice/bob",
        "alice\\bob",
        "alice..bob",
        "alice\x00bob",
        "alice%40example.com",
        "system",
        "backtest_results",
    ],
)
def test_user_field_root_rejects_traversal_and_invalid_ids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_user_id: str
) -> None:
    monkeypatch.setenv("RIVUS_DATA_ROOT", str(tmp_path))

    with pytest.raises(ValueError):
        user_field_root(bad_user_id)


def test_field_store_requires_explicit_allow_private_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RIVUS_DATA_ROOT", str(tmp_path))
    alice_root = user_field_root("alice")

    with pytest.raises(ValueError, match="allow_private_root=True"):
        FieldStore(_DEFS, location=FieldStoreLocation(root=alice_root))

    with pytest.raises(ValueError, match="allow_private_root=True"):
        FieldStore(
            _DEFS,
            location=FieldStoreLocation(root=canonical_field_root(), private_root=alice_root),
        )


def test_private_root_writes_stay_isolated_and_layered_reader_prefers_canonical(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RIVUS_DATA_ROOT", str(tmp_path))
    alice_root = user_field_root("alice")
    bob_root = user_field_root("bob")

    alice_writer = FieldStore(
        _DEFS,
        location=FieldStoreLocation(root=alice_root, allow_private_root=True),
    )
    alice_writer.append("AAPL", _FIELD, FieldObservation(timestamp=_TS, value=42.5))
    assert alice_writer.root.resolve() != canonical_field_root().resolve()
    assert alice_writer.allow_private_root is True
    assert alice_writer.series_path(_FIELD, "AAPL").exists()
    assert not (canonical_field_root() / _FIELD / "AAPL.parquet").exists()

    # Layered reader for Alice resolves canonical first, then Alice's private root.
    alice_reader = FieldStore(
        _DEFS,
        location=FieldStoreLocation(
            root=canonical_field_root(),
            private_root=alice_root,
            allow_private_root=True,
        ),
    )
    rows_alice = alice_reader.read_raw("AAPL", _FIELD, None, _TS)
    assert len(rows_alice) == 1
    assert rows_alice[0].value == pytest.approx(42.5)

    # Layered reader for Bob MUST NOT see Alice's private series.
    bob_reader = FieldStore(
        _DEFS,
        location=FieldStoreLocation(root=canonical_field_root(), private_root=bob_root),
        allow_private_root=True,
    )
    assert not bob_reader.series_exists(_FIELD, "AAPL")
    with pytest.raises(FieldCoverageError):
        bob_reader.read_raw("AAPL", _FIELD, None, _TS)

    # When canonical series also exists, canonical wins over private fallback.
    canonical_writer = FieldStore(
        _DEFS,
        location=FieldStoreLocation(root=tmp_path / "canonical_copy"),
    )
    canonical_writer.append("AAPL", _FIELD, FieldObservation(timestamp=_TS, value=99.0))
    layered_with_canonical = FieldStore(
        _DEFS,
        location=FieldStoreLocation(
            root=tmp_path / "canonical_copy",
            private_root=alice_root,
            allow_private_root=True,
        ),
    )
    rows_canonical = layered_with_canonical.read_raw("AAPL", _FIELD, None, _TS)
    assert len(rows_canonical) == 1
    assert rows_canonical[0].value == pytest.approx(99.0)
