"""Tests for per-user private field root resolution and FieldStore isolation."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import cast

import pytest

from rivus.core.market_data.bars.bar_builder import Frequency
from rivus.core.market_data.catalog.field_definition import FieldDefinition
from rivus.core.market_data.fields.constant import UNBOUNDED_CARRY
from rivus.core.market_data.fields.errors import FieldCoverageError
from rivus.core.market_data.fields.field.store import (
    FieldSeriesPolicy,
    FieldStore,
    FieldStoreLocation,
    canonical_field_root,
    user_field_root,
    user_fields_base_root,
)
from rivus.core.market_data.fields.field.types import FieldCadence, FieldObservation
from rivus.core.market_data.fields.ingestion.constant import XBRL_BOOK_VALUE_PS
from rivus.core.market_data.fields.ingestion.field.writer import (
    latest_observation_timestamp,
    read_full_series,
    write_field_series,
)
from rivus.core.market_data.fields.types import AlignmentPolicy, CarryRoute
from rivus.core.market_data.trading_calendar import MarketCalendar
from rivus.core.research.features.bar.grid import BarGrid

_FIELD = "test_private_metric"


def _field_def(name: str) -> FieldDefinition:
    return FieldDefinition(
        name=name,
        cadence=FieldCadence.DAILY,
        alignment_policy=AlignmentPolicy.FFILL,
        carry=UNBOUNDED_CARRY,
        description="Test private metric.",
    )


_DEFS = {_FIELD: _field_def(_FIELD)}
_TS = datetime(2026, 1, 15, 20, 0, tzinfo=timezone.utc)


def test_user_field_root_is_lowercase_and_case_insensitive_collision_free(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RIVUS_DATA_ROOT", str(tmp_path))

    root_email = user_field_root("alice@example.com")
    assert root_email.parent == user_fields_base_root()
    assert root_email.name.startswith("u_")
    assert root_email.name == root_email.name.lower()
    assert len(root_email.name.encode("utf-8")) <= 255
    assert root_email.resolve() != canonical_field_root().resolve()

    # Valid OIDC pipe, email plus-tag, and NAME_MAX=255 ids all produce distinct roots.
    root_oidc = user_field_root("auth0|alice-tenant")
    root_plus = user_field_root("alice+tag@example.com")
    root_max = user_field_root("a" * 255)
    assert len({root_email.name, root_oidc.name, root_plus.name, root_max.name}) == 4

    # Case-variant tenant IDs MUST NOT collide even on case-insensitive filesystems (APFS/NTFS).
    upper_alice = user_field_root("Alice")
    lower_alice = user_field_root("alice")
    assert upper_alice != lower_alice
    assert upper_alice.name.lower() != lower_alice.name.lower()

    upper_store = FieldStore(
        _DEFS, location=FieldStoreLocation(root=upper_alice, allow_private_root=True)
    )
    lower_store = FieldStore(
        _DEFS, location=FieldStoreLocation(root=lower_alice, allow_private_root=True)
    )
    upper_store.append("AAPL", _FIELD, FieldObservation(timestamp=_TS, value=101.0))
    assert not lower_store.series_exists(_FIELD, "AAPL")
    lower_store.append("AAPL", _FIELD, FieldObservation(timestamp=_TS, value=202.0))
    assert upper_store.read_raw("AAPL", _FIELD, None, _TS)[0].value == pytest.approx(101.0)
    assert lower_store.read_raw("AAPL", _FIELD, None, _TS)[0].value == pytest.approx(202.0)


@pytest.mark.parametrize(
    "bad_user_id",
    [
        "",
        "   ",
        " alice",
        "alice ",
        ".",
        "..",
        ".alice",
        "alice.",
        "../bob",
        "alice/bob",
        "alice\\bob",
        "alice..bob",
        "alice\x00bob",
        "alice\nbob",
        "alice%40example.com",
        "system",
        "SYSTEM",
        "backtest_results",
        "Backtest_Results",
        "a" * 256,
        "a" * 5000,
    ],
)
def test_user_field_root_rejects_traversal_overlong_and_invalid_ids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_user_id: str
) -> None:
    monkeypatch.setenv("RIVUS_DATA_ROOT", str(tmp_path))

    with pytest.raises(ValueError):
        user_field_root(bad_user_id)


@pytest.mark.parametrize("non_str", [None, 123, ["alice"], b"alice"])
def test_user_field_root_rejects_non_str_with_value_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, non_str: object
) -> None:
    monkeypatch.setenv("RIVUS_DATA_ROOT", str(tmp_path))

    with pytest.raises(ValueError):
        user_field_root(cast(str, non_str))


def test_user_field_root_rejects_sibling_tenant_symlink(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RIVUS_DATA_ROOT", str(tmp_path))
    victim = user_field_root("victim")
    victim.mkdir(parents=True)
    attacker = user_field_root("attacker")
    attacker.symlink_to(victim)

    with pytest.raises(ValueError, match="symlink"):
        user_field_root("attacker")

    with pytest.raises(ValueError, match="symlink"):
        FieldStore(_DEFS, location=FieldStoreLocation(root=attacker, allow_private_root=True))


def test_field_store_requires_explicit_bool_allow_private_root_and_checks_event_root(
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

    # event_root under user_fields MUST also require explicit allow_private_root=True.
    with pytest.raises(ValueError, match="allow_private_root=True"):
        FieldStore(
            _DEFS,
            location=FieldStoreLocation(
                root=canonical_field_root(),
                event_root=alice_root,
                event_field_names=frozenset({_FIELD}),
                allow_private_root=False,
            ),
        )

    # Non-bool truthy values MUST NOT spoof allow_private_root.
    for spoof in ("false", "0", "true", 1, 0, [0], None):
        bad_flag = cast(bool, spoof)
        with pytest.raises(TypeError, match="must be a bool"):
            FieldStoreLocation(root=alice_root, allow_private_root=bad_flag)
        with pytest.raises(TypeError, match="must be a bool"):
            FieldStore(
                _DEFS,
                location=FieldStoreLocation(root=alice_root),
                allow_private_root=bad_flag,
            )


def test_field_store_rejects_parent_dir_and_arbitrary_private_roots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RIVUS_DATA_ROOT", str(tmp_path))
    base = user_fields_base_root()
    base.mkdir(parents=True, exist_ok=True)

    # Mounting user_fields parent directory as root, event_root, or private_root MUST fail.
    with pytest.raises(ValueError, match="parent directory"):
        FieldStore(_DEFS, location=FieldStoreLocation(root=base, allow_private_root=True))
    with pytest.raises(ValueError, match="parent directory"):
        FieldStore(
            _DEFS,
            location=FieldStoreLocation(
                root=canonical_field_root(),
                event_root=base,
                event_field_names=frozenset({_FIELD}),
                allow_private_root=True,
            ),
        )
    with pytest.raises(ValueError, match="parent directory"):
        FieldStore(
            _DEFS,
            location=FieldStoreLocation(
                root=canonical_field_root(),
                private_root=base,
                allow_private_root=True,
            ),
        )

    # Arbitrary private_root outside user_fields_base_root() MUST fail.
    with pytest.raises(ValueError, match="direct single-user child"):
        FieldStore(
            _DEFS,
            location=FieldStoreLocation(
                root=canonical_field_root(),
                private_root=tmp_path,
                allow_private_root=True,
            ),
        )

    # Nested grandchild inside user_fields MUST fail.
    nested = base / "alice" / "nested"
    nested.mkdir(parents=True, exist_ok=True)
    with pytest.raises(ValueError, match="direct single-user child"):
        FieldStore(
            _DEFS,
            location=FieldStoreLocation(
                root=canonical_field_root(),
                private_root=nested,
                allow_private_root=True,
            ),
        )


def test_series_path_blocks_cross_tenant_canonical_storage_name_and_symlink_escapes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RIVUS_DATA_ROOT", str(tmp_path))
    alice_root = user_field_root("alice")
    bob_root = user_field_root("bob")

    # 1. Cross-tenant field name traversal: ../bob/pwn
    malicious_defs = {
        "../bob/pwn": _field_def("../bob/pwn"),
        "../../fields/pwn_canonical": _field_def("../../fields/pwn_canonical"),
        "sym_field": _field_def("sym_field"),
        "m": _field_def("m"),
    }
    alice_store = FieldStore(
        malicious_defs,
        location=FieldStoreLocation(root=alice_root, allow_private_root=True),
    )
    with pytest.raises(ValueError):
        alice_store.append("AAPL", "../bob/pwn", FieldObservation(timestamp=_TS, value=1.0))
    assert not (bob_root / "pwn" / "AAPL.parquet").exists()

    # 2. Shared-catalog escape: ../../fields/pwn_canonical
    with pytest.raises(ValueError):
        alice_store.append(
            "AAPL", "../../fields/pwn_canonical", FieldObservation(timestamp=_TS, value=2.0)
        )
    assert not (canonical_field_root() / "pwn_canonical" / "AAPL.parquet").exists()

    # 3. storage_names traversal rejected at construction time
    with pytest.raises(ValueError):
        FieldStore(
            {"m": _field_def("m")},
            location=FieldStoreLocation(
                root=alice_root,
                storage_names={"m": "../bob/via_storage_name"},
                allow_private_root=True,
            ),
        )
    assert not (bob_root / "via_storage_name" / "AAPL.parquet").exists()

    # 4. Symlink inside tenant dir pointing at another tenant's series
    bob_store = FieldStore(
        {"pwn": _field_def("pwn")},
        location=FieldStoreLocation(root=bob_root, allow_private_root=True),
    )
    bob_store.append("AAPL", "pwn", FieldObservation(timestamp=_TS, value=777.0))
    alice_root.mkdir(parents=True, exist_ok=True)
    (alice_root / "sym_field").symlink_to(bob_root / "pwn")

    with pytest.raises(ValueError, match="symlink"):
        alice_store.read_raw("AAPL", "sym_field", None, _TS)
    with pytest.raises(ValueError, match="symlink"):
        alice_store.series_exists("sym_field", "AAPL")
    with pytest.raises(ValueError, match="symlink"):
        alice_store.existing_series_keys([("sym_field", "AAPL")])

    # 5. Leaf parquet file symlink pointing at another tenant's parquet file
    (alice_root / "m").mkdir(parents=True, exist_ok=True)
    (alice_root / "m" / "AAPL.parquet").symlink_to(bob_root / "pwn" / "AAPL.parquet")
    with pytest.raises(ValueError, match="symlink"):
        alice_store.read_raw("AAPL", "m", None, _TS)
    with pytest.raises(ValueError, match="symlink"):
        alice_store.series_exists("m", "AAPL")


def test_private_root_writes_stay_isolated_and_layered_reader_enforces_readonly_and_parity(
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

    # Canonical-only store NEVER sees Alice's private keys in series_exists or existing_series_keys.
    canonical_only = FieldStore(_DEFS, location=FieldStoreLocation(root=canonical_field_root()))
    assert not canonical_only.series_exists(_FIELD, "AAPL")
    assert canonical_only.existing_series_keys([(_FIELD, "AAPL")]) == set()

    # Layered reader for Alice resolves canonical first, then Alice's private root.
    alice_reader = FieldStore(
        _DEFS,
        location=FieldStoreLocation(
            root=canonical_field_root(),
            private_root=alice_root,
            allow_private_root=True,
        ),
    )
    assert alice_reader.series_exists(_FIELD, "AAPL")
    assert alice_reader.existing_series_keys([(_FIELD, "AAPL")]) == {(_FIELD, "AAPL")}
    rows_alice = alice_reader.read_raw("AAPL", _FIELD, None, _TS)
    assert len(rows_alice) == 1
    assert rows_alice[0].value == pytest.approx(42.5)

    # Layered store MUST be read-only: write_field_series (even with empty observations!)
    # MUST raise and NEVER leak Alice's private bounds as canonical bounds.
    with pytest.raises(ValueError, match="read-only"):
        write_field_series(alice_reader, "AAPL", _FIELD, [])
    with pytest.raises(ValueError, match="read-only"):
        alice_reader.append("AAPL", _FIELD, FieldObservation(timestamp=_TS, value=1.0))
    with pytest.raises(ValueError, match="read-only"):
        alice_reader.remove_series("AAPL", _FIELD)
    assert not (canonical_field_root() / _FIELD / "AAPL.parquet").exists()

    # Layered reader for Bob MUST NOT see Alice's private series.
    bob_reader = FieldStore(
        _DEFS,
        location=FieldStoreLocation(root=canonical_field_root(), private_root=bob_root),
        allow_private_root=True,
    )
    assert not bob_reader.series_exists(_FIELD, "AAPL")
    assert bob_reader.existing_series_keys([(_FIELD, "AAPL")]) == set()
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


@pytest.mark.parametrize("empty_id", ["", "   ", "us_equity:"])
def test_empty_instrument_id_reads_as_no_data_while_writes_stay_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, empty_id: str
) -> None:
    monkeypatch.setenv("RIVUS_DATA_ROOT", str(tmp_path))
    alice_root = user_field_root("alice")
    defs = {_FIELD: _field_def(_FIELD), XBRL_BOOK_VALUE_PS: _field_def(XBRL_BOOK_VALUE_PS)}
    policy = FieldSeriesPolicy(carry_route=CarryRoute.ENGINE)
    grid = BarGrid(Frequency.D_1, MarketCalendar.CONTINUOUS)

    store = FieldStore(defs, location=FieldStoreLocation(root=tmp_path / "fields"), policy=policy)
    store.append("AAPL", _FIELD, FieldObservation(timestamp=_TS, value=12.5))
    # Even a stray dotfile named ``.parquet`` must never match an empty instrument id.
    (store.root / _FIELD / ".parquet").write_bytes(b"not-a-series")
    layered = FieldStore(
        defs,
        location=FieldStoreLocation(
            root=store.root,
            private_root=alice_root,
            allow_private_root=True,
        ),
        policy=policy,
    )

    for reader in (store, layered):
        assert reader.series_exists(_FIELD, empty_id) is False
        assert reader.existing_series_keys([(_FIELD, empty_id), (_FIELD, "AAPL")]) == {
            (_FIELD, "AAPL")
        }
        assert latest_observation_timestamp(reader, empty_id, _FIELD) is None
        assert read_full_series(reader, empty_id, _FIELD) == []
        assert reader.split_factor_unknown(empty_id, XBRL_BOOK_VALUE_PS, _TS, "1d") is False
        with pytest.raises(FieldCoverageError):
            reader.read_stored(empty_id, _FIELD)
        with pytest.raises(FieldCoverageError):
            reader.read_raw(empty_id, _FIELD, None, _TS)
        with pytest.raises(FieldCoverageError):
            reader.read_aligned(empty_id, _FIELD, 1, grid, _TS)

    # Writes and direct series_path resolution MUST continue refusing empty instrument ids.
    obs = FieldObservation(timestamp=_TS, value=1.0)
    with pytest.raises(ValueError, match="empty filename"):
        store.series_path(_FIELD, empty_id)
    with pytest.raises(ValueError, match="empty filename"):
        store.append(empty_id, _FIELD, obs)
    with pytest.raises(ValueError, match="empty filename"):
        store.append_many(empty_id, _FIELD, [obs])
    with pytest.raises(ValueError, match="empty filename"):
        store.append_newer_many(empty_id, _FIELD, [])
    with pytest.raises(ValueError, match="empty filename"):
        store.insert_missing_many(empty_id, _FIELD, [])
    with pytest.raises(ValueError, match="empty filename"):
        write_field_series(store, empty_id, _FIELD, [obs])
    with pytest.raises(ValueError, match="empty filename"):
        write_field_series(store, empty_id, _FIELD, [])
    with pytest.raises(ValueError, match="empty filename"):
        store.remove_series(empty_id, _FIELD)


@pytest.mark.parametrize("empty_id", ["", "   ", "us_equity:"])
def test_empty_instrument_id_still_enforces_traversal_symlink_and_control_char_checks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, empty_id: str
) -> None:
    monkeypatch.setenv("RIVUS_DATA_ROOT", str(tmp_path))
    alice_root = user_field_root("alice")
    bob_root = user_field_root("bob")
    defs = {
        _FIELD: _field_def(_FIELD),
        "../bob/pwn": _field_def("../bob/pwn"),
        "sym_field": _field_def("sym_field"),
    }
    store = FieldStore(defs, location=FieldStoreLocation(root=tmp_path / "fields"))
    layered = FieldStore(
        defs,
        location=FieldStoreLocation(
            root=store.root,
            private_root=alice_root,
            allow_private_root=True,
        ),
    )

    obs = FieldObservation(timestamp=_TS, value=1.0)
    bob_store = FieldStore(
        {"pwn": _field_def("pwn")},
        location=FieldStoreLocation(root=bob_root, allow_private_root=True),
    )
    bob_store.append("AAPL", "pwn", obs)
    alice_root.mkdir(parents=True, exist_ok=True)
    (alice_root / "sym_field").symlink_to(bob_root / "pwn")

    for reader in (store, layered):
        with pytest.raises(ValueError):
            reader.series_exists("../bob/pwn", empty_id)
        with pytest.raises(ValueError):
            reader.existing_series_keys([("../bob/pwn", empty_id)])
        with pytest.raises(ValueError):
            reader.read_stored(empty_id, "../bob/pwn")

    with pytest.raises(ValueError, match="symlink"):
        layered.series_exists("sym_field", empty_id)
    with pytest.raises(ValueError, match="symlink"):
        layered.existing_series_keys([("sym_field", empty_id)])
    with pytest.raises(ValueError, match="symlink"):
        layered.read_stored(empty_id, "sym_field")

    for bad_id in ("\x00", "AAPL\x00", "AAPL\n"):
        with pytest.raises(ValueError, match="control characters"):
            store.series_exists(_FIELD, bad_id)
        with pytest.raises(ValueError, match="control characters"):
            store.read_stored(bad_id, _FIELD)
        with pytest.raises(ValueError, match="control characters"):
            write_field_series(store, bad_id, _FIELD, [obs])
