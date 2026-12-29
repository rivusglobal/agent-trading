"""Typed, non-executable child->parent result transport for bounded user ML code.

The bounded child runs UNTRUSTED user code, and its result file is read by the
CREDENTIALED parent. The result therefore must never be a format that can run
code on load (pickle, joblib, dill, ``np.load(allow_pickle=True)``). The wire
format here is an uncompressed ``.npz`` of plain fixed-dtype numpy arrays,
loaded with ``allow_pickle=False`` (object arrays are rejected by numpy itself)
and then validated against the exact schema below. A value of the wrong type raises
:class:`TypeError`; any other unexpected content raises :class:`ValueError`. There are
no fallbacks or defaults.

Schema: one entry per instrument in ``dict[str, TargetResult]``. The archive
holds exactly ``names`` (1-D unicode array of instrument keys, in order) plus,
for each index ``i``, ``{i}.target`` (float64), ``{i}.valid`` (bool),
``{i}.sample_weight`` (float64) and ``{i}.timestamps`` (datetime64), all 1-D and
equal length. ``instrument_ids`` is NOT transported: the contract is that every
element equals the instrument key, so the parent rebuilds it from the key (the
writer enforces the contract). The child-side writer and parent-side reader live
in this one module so they cannot drift.
"""

from __future__ import annotations

import io
import zipfile
from typing import IO, Sequence

import numpy as np

from rivus.core.research.ml.target.result import TargetResult

# Hard bounds on what the parent will accept from the untrusted child.
MAX_INSTRUMENTS: int = 2_000
MAX_ROWS_PER_INSTRUMENT: int = 20_000_000
# Total rows across instruments, e.g. 500 instruments x 100k hourly bars.
MAX_TOTAL_ROWS: int = 50_000_000
_NPY_HEADER_BYTES = 256  # generous per-member .npy header + zip entry overhead
_MAX_NAME_CHARS = 64

_ZIP_MAGIC = b"PK\x03\x04"
# np.savez writes zip64 members; the highest extract_version the writer emits.
_MAX_EXTRACT_VERSION = zipfile.ZIP64_VERSION
_NAMES_KEY = "names"
_FIELDS: tuple[tuple[str, str], ...] = (
    ("target", "f"),
    ("valid", "b"),
    ("sample_weight", "f"),
    ("timestamps", "M"),
)
_FIELD_DTYPES = {
    "target": np.dtype(np.float64),
    "valid": np.dtype(np.bool_),
    "sample_weight": np.dtype(np.float64),
    "timestamps": np.dtype("datetime64[ns]"),
}
# Derived, not pinned: rows x per-row bytes (8+1+8+8 = 25) + per-member headers
# + the unicode names array (4 bytes/char). 50M rows -> ~1.25 GB + <1 MB.
MAX_RESULT_FILE_BYTES: int = (
    MAX_TOTAL_ROWS * sum(d.itemsize for d in _FIELD_DTYPES.values())
    + MAX_INSTRUMENTS * len(_FIELDS) * _NPY_HEADER_BYTES
    + MAX_INSTRUMENTS * _MAX_NAME_CHARS * 4
)


def check_label_results(results: object) -> dict[str, TargetResult]:
    """Strict, coercion-free schema check shared by submission and transport.

    The submission-time smoke check (``label_transform_validator``) and the
    child's writer both call this, so a label that passes submission cannot die
    later at the transport. ``target``/``sample_weight`` must be float64,
    ``valid`` bool, ``timestamps`` datetime64 (any unit), all 1-D of one length,
    and every ``instrument_ids`` element must equal the instrument key.
    """
    if not isinstance(results, dict):
        raise TypeError(f"label calculator returned {type(results).__name__}, expected dict")
    for name, res in results.items():
        if not isinstance(name, str):
            raise TypeError("label result keys must all be str instrument ids")
        if not isinstance(res, TargetResult):
            raise TypeError(f"label result for {name!r} is {type(res).__name__}, not TargetResult")
        cols = {f: getattr(res, f) for f, _ in _FIELDS}
        for f, kind in _FIELDS:
            _check_1d(cols[f], kind, f"{name}.{f}")
        for f, dt in _FIELD_DTYPES.items():
            if f != "timestamps" and cols[f].dtype != dt:
                raise ValueError(f"{name}.{f}: expected {dt}, got {cols[f].dtype}")
        n = len(cols["target"])
        if any(len(c) != n for c in cols.values()):
            raise ValueError(f"{name}: columns have unequal lengths")
        ids = res.instrument_ids
        if (
            not isinstance(ids, np.ndarray)
            or ids.shape != (n,)
            or not (ids.astype(str) == name).all()
        ):
            raise ValueError(
                f"instrument_ids for {name!r} must be {n} elements all equal to the key"
            )
    return results


def write_label_results(results: object, out: IO[bytes]) -> None:
    """Child side: validate ``results`` and write them as a plain-array ``.npz`` to ``out``."""
    checked = check_label_results(results)
    names = list(checked)
    arrays: dict[str, np.ndarray] = {_NAMES_KEY: np.array(names, dtype=np.str_)}
    for i, name in enumerate(names):
        for field, _ in _FIELDS:
            # astype to the canonical dtype after the exact-dtype check: a copy that
            # drops any dtype metadata (np.savez warns "metadata on a dtype is not
            # saved") and normalizes the datetime unit to ns; no value changes.
            arrays[f"{i}.{field}"] = getattr(checked[name], field).astype(_FIELD_DTYPES[field])
    with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as archive:
        for key, array in arrays.items():
            member = io.BytesIO()
            np.lib.format.write_array(member, array, allow_pickle=False)
            archive.writestr(f"{key}.npy", member.getvalue())


def _check_1d(arr: object, kind: str, label: str) -> np.ndarray:
    if not isinstance(arr, np.ndarray):
        raise TypeError(f"{label}: member is {type(arr).__name__}, not an .npy array")
    if arr.ndim != 1 or arr.dtype.kind != kind:
        raise ValueError(f"{label}: expected 1-D dtype kind {kind!r}, got {arr.ndim}-D {arr.dtype}")
    if len(arr) > MAX_ROWS_PER_INSTRUMENT:
        raise ValueError(f"{label}: {len(arr)} rows exceeds {MAX_ROWS_PER_INSTRUMENT}")
    return arr


def read_label_results(fh: IO[bytes], requested: Sequence[str]) -> dict[str, TargetResult]:
    """Parent side: load and strictly validate an untrusted child result stream.

    ``fh`` is the descriptor the sandbox adapter already opened without following a symlink
    and without blocking on a FIFO, and checked to be a regular file within
    ``MAX_RESULT_FILE_BYTES``; the same stream serves the zip inspection and the numpy load,
    so the file cannot be swapped between check and use. ``requested`` is the instrument list
    the parent asked for; the result may not contain any other key.
    """
    # np.load sniffs the magic: a valid .npy prefix with a zip appended would
    # make it return a bare ndarray. Require the zip local-header magic first.
    if fh.read(len(_ZIP_MAGIC)) != _ZIP_MAGIC:
        raise ValueError("result file does not start with the zip magic")
    fh.seek(0)
    # Bound declared uncompressed size and compression BEFORE numpy touches a member.
    with zipfile.ZipFile(fh) as zf:
        infos = zf.infolist()
        if sum(i.file_size for i in infos) > MAX_RESULT_FILE_BYTES:
            raise ValueError("result archive declares too much uncompressed data")
        # flag_bits != 0 covers encryption, patched/compressed-data and other
        # features the stdlib cannot read; the writer never sets any.
        if any(i.compress_type != zipfile.ZIP_STORED or i.flag_bits for i in infos):
            raise ValueError("result archive has a compressed or flagged member")
        if any(i.extract_version > _MAX_EXTRACT_VERSION for i in infos):
            raise ValueError("result archive needs a newer zip version than the writer emits")
    fh.seek(0)
    return _validate(fh, requested)


def _validate(fh: IO[bytes], requested: Sequence[str]) -> dict[str, TargetResult]:
    npz = np.load(fh, allow_pickle=False)
    if not isinstance(npz, np.lib.npyio.NpzFile):
        raise TypeError("result file is not an .npz archive")
    with npz:
        files = set(npz.files)
        if _NAMES_KEY not in files:
            raise ValueError("result archive has no 'names' entry")
        names_arr = _check_1d(npz[_NAMES_KEY], "U", _NAMES_KEY)
        if len(names_arr) > MAX_INSTRUMENTS:
            raise ValueError(f"{len(names_arr)} instruments exceeds {MAX_INSTRUMENTS}")
        names = [str(n) for n in names_arr]
        if len(set(names)) != len(names):
            raise ValueError("duplicate instrument names in result")
        extra = set(names) - set(requested)
        if extra:
            raise ValueError(
                f"result contains instruments that were not requested: {sorted(extra)[:5]}"
            )
        expected = {_NAMES_KEY} | {f"{i}.{f}" for i in range(len(names)) for f, _ in _FIELDS}
        if files != expected:
            raise ValueError(f"unexpected result entries: {sorted(files ^ expected)[:5]}")
        out: dict[str, TargetResult] = {}
        total_rows = 0
        for i, name in enumerate(names):
            cols = {f: _check_1d(npz[f"{i}.{f}"], kind, f"{name}.{f}") for f, kind in _FIELDS}
            for f, dt in _FIELD_DTYPES.items():
                if cols[f].dtype != dt:
                    raise ValueError(f"{name}.{f}: expected {dt}, got {cols[f].dtype}")
            n = len(cols["target"])
            if any(len(c) != n for c in cols.values()):
                raise ValueError(f"{name}: columns have unequal lengths")
            total_rows += n
            if total_rows > MAX_TOTAL_ROWS:
                raise ValueError(f"total rows exceed {MAX_TOTAL_ROWS}")
            out[name] = TargetResult(
                target=cols["target"],
                valid=cols["valid"],
                sample_weight=cols["sample_weight"],
                timestamps=cols["timestamps"],
                instrument_ids=np.full(n, name, dtype=object),
            )
    return out
