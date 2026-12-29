import os
import threading
from collections.abc import Iterator
from contextlib import AbstractContextManager
from pathlib import Path

import pytest

from rivus.adapters.local.storage.local_backend import LocalStorageBackend

FILES = (
    "bar/consolidated/us_equity_A_1d_202401_M.feather",
    "bar/consolidated/us_equity_AA_1d_202401_M.feather",
    "bar/consolidated/us_equity_A_1d_extra/nested.feather",
    "bar/consolidated-old/us_equity_A_1d_202401_M.feather",
    "bar/readme",
)


@pytest.fixture
def backend(tmp_path: Path) -> LocalStorageBackend:
    for key in FILES:
        (tmp_path / key).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / key).write_bytes(b"x")
    return LocalStorageBackend(tmp_path)


@pytest.mark.parametrize(
    "prefix",
    ["", "ba", "bar/", "bar/consolidated/us_equity_A_1d_", "bar/consolidated/us_equity_A", "no/"],
)
def test_listing_is_a_string_prefix_match_over_every_file(
    backend: LocalStorageBackend, prefix: str
) -> None:
    assert backend.list_keys(prefix) == [k for k in sorted(FILES, key=Path) if k.startswith(prefix)]


def test_a_prefix_naming_a_directory_lists_only_that_directory(
    backend: LocalStorageBackend,
) -> None:
    assert "bar/consolidated-old/us_equity_A_1d_202401_M.feather" not in backend.list_keys(
        "bar/consolidated"
    )


def test_a_name_prefix_never_reads_a_directory_that_cannot_match(
    backend: LocalStorageBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    scanned: list[str] = []
    real_scandir = os.scandir

    def recording_scandir(path: str) -> Iterator[os.DirEntry[str]]:
        scanned.append(path)
        return real_scandir(path)

    monkeypatch.setattr(os, "scandir", recording_scandir)
    backend.list_keys("bar/consolidated/us_equity_AA_")
    assert [Path(p).name for p in scanned] == ["consolidated"]


def test_list_entries_skips_entries_deleted_between_scan_and_stat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = LocalStorageBackend(tmp_path)
    keep_direct = "bar/consolidated/keep.feather"
    vanish_direct = "bar/consolidated/vanish.feather"
    keep_nested = "bar/consolidated/sub/keep.feather"
    vanish_nested = "bar/consolidated/sub/vanish.feather"
    for key in (keep_direct, vanish_direct, keep_nested, vanish_nested):
        backend.write_bytes(key, b"data")

    real_scandir = os.scandir

    class _UnlinkingScandir(AbstractContextManager[Iterator[os.DirEntry[str]]]):
        def __init__(self, path: os.PathLike[str] | str) -> None:
            self._inner = real_scandir(path)

        def __enter__(self) -> Iterator[os.DirEntry[str]]:
            entries = list(self._inner.__enter__())
            (tmp_path / vanish_direct).unlink(missing_ok=True)
            return iter(entries)

        def __exit__(self, *exc: object) -> None:
            self._inner.__exit__(*exc)

    def _unlinking_scandir(path: os.PathLike[str] | str):
        if Path(path) != tmp_path / "bar/consolidated":
            return real_scandir(path)
        return _UnlinkingScandir(path)

    real_walk = os.walk

    def _unlinking_walk(path: os.PathLike[str] | str):
        for dirpath, dirnames, filenames in real_walk(path):
            (tmp_path / vanish_nested).unlink(missing_ok=True)
            yield dirpath, dirnames, filenames

    monkeypatch.setattr(os, "scandir", _unlinking_scandir)
    monkeypatch.setattr(os, "walk", _unlinking_walk)

    entries = backend.list_entries("bar/consolidated/")
    assert entries == {
        keep_direct: (tmp_path / keep_direct).stat().st_mtime,
        keep_nested: (tmp_path / keep_nested).stat().st_mtime,
    }


def test_list_entries_propagates_non_enoent_stat_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = LocalStorageBackend(tmp_path)
    backend.write_bytes("bar/direct.feather", b"data")
    backend.write_bytes("bar/sub/nested.feather", b"data")

    real_stat = os.stat

    def _deny_nested(
        path: os.PathLike[str] | str,
        *,
        dir_fd: int | None = None,
        follow_symlinks: bool = True,
    ) -> os.stat_result:
        if str(path).endswith("nested.feather"):
            raise PermissionError("denied")
        return real_stat(path, dir_fd=dir_fd, follow_symlinks=follow_symlinks)

    monkeypatch.setattr(os, "stat", _deny_nested)
    with pytest.raises(PermissionError, match="denied"):
        backend.list_entries("bar/")

    monkeypatch.undo()
    real_scandir = os.scandir

    class _DeniedEntry:
        def __init__(self, inner: os.DirEntry[str]) -> None:
            self._inner = inner
            self.name = inner.name
            self.path = inner.path

        def is_dir(self, *, follow_symlinks: bool = True) -> bool:
            return self._inner.is_dir(follow_symlinks=follow_symlinks)

        def stat(self, *, follow_symlinks: bool = True) -> os.stat_result:
            del follow_symlinks
            raise PermissionError("direct denied")

    class _DeniedScandir(AbstractContextManager[Iterator[_DeniedEntry]]):
        def __init__(self, path: os.PathLike[str] | str) -> None:
            self._inner = real_scandir(path)

        def __enter__(self) -> Iterator[_DeniedEntry]:
            return (_DeniedEntry(entry) for entry in self._inner.__enter__())

        def __exit__(self, *exc: object) -> None:
            self._inner.__exit__(*exc)

    monkeypatch.setattr(os, "scandir", _DeniedScandir)
    with pytest.raises(PermissionError, match="direct denied"):
        backend.list_entries("bar/direct")


def test_list_entries_survives_concurrent_create_and_delete(tmp_path: Path) -> None:
    backend = LocalStorageBackend(tmp_path)
    anchor_key = "bar/consolidated/anchor.feather"
    backend.write_bytes(anchor_key, b"stable")
    anchor_mtime = (tmp_path / anchor_key).stat().st_mtime

    stop = threading.Event()
    writer_started = threading.Event()
    errors: list[Exception] = []

    def _churn_files() -> None:
        try:
            for idx in range(250):
                key = f"bar/consolidated/ephemeral_{idx % 8}.feather"
                backend.write_bytes(key, b"payload")
                writer_started.set()
                backend.delete(key)
        except OSError as exc:
            errors.append(exc)
        finally:
            stop.set()

    writer = threading.Thread(target=_churn_files)
    writer.start()
    assert writer_started.wait(timeout=5.0)
    listings = 0
    while not stop.is_set() or listings < 20:
        entries = backend.list_entries("bar/consolidated/")
        assert entries[anchor_key] == anchor_mtime
        listings += 1
        if stop.is_set():
            break
    writer.join(timeout=10.0)
    assert not writer.is_alive()
    assert not errors
    assert listings > 0
