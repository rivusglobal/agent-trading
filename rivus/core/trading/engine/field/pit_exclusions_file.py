"""Parent-to-child JSON handoff for catalog-verified field PIT exclusions.

The running engine child holds no database credentials, so its trusted parent resolves verified
``FieldPitExclusion`` rows from the field catalog and publishes them to one private JSON file
pointed to by :data:`FIELD_PIT_EXCLUSIONS_FILE_ENV`. Reads are fail-closed: an absent,
untrusted, oversized, or malformed file yields an empty mapping so genuine stale cells still
alert and the engine never crashes.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Final, Mapping

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from rivus.core.infra.process.env_hook import read_process_env
from rivus.core.market_data.catalog.field_client_availability import FieldPitExclusion
from rivus.core.market_data.local_file_io import UntrustedFileError, require_local_file_io

logger = logging.getLogger(__name__)

FIELD_PIT_EXCLUSIONS_FILE_ENV: Final[str] = "RIVUS_FIELD_PIT_EXCLUSIONS_FILE"
MAX_PIT_EXCLUSIONS_FILE_BYTES: Final[int] = 4 * 1024 * 1024


class _PitExclusionRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    field_name: str = Field(min_length=1)
    instrument_id: str = Field(min_length=1)
    pit_exclusion: FieldPitExclusion


class _PitExclusionsSnapshot(BaseModel):
    model_config = ConfigDict(frozen=True)

    entries: tuple[_PitExclusionRecord, ...]


def write_pit_exclusions_file(
    path: Path,
    exclusions: Mapping[tuple[str, str], FieldPitExclusion],
) -> None:
    """Atomically write ``exclusions`` as a mode-0600 JSON snapshot at ``path``."""
    snapshot = _PitExclusionsSnapshot(
        entries=tuple(
            _PitExclusionRecord(
                field_name=field_name,
                instrument_id=instrument_id,
                pit_exclusion=exclusion,
            )
            for (field_name, instrument_id), exclusion in sorted(exclusions.items())
        )
    )
    payload = snapshot.model_dump_json().encode("utf-8")
    file_io = require_local_file_io()
    file_io.make_parent_dir(path)
    file_io.replace_private_bytes(path, payload)


def read_pit_exclusions_file(
    path: Path,
    *,
    owner_uid: int | None = None,
) -> dict[tuple[str, str], FieldPitExclusion]:
    """Read and validate a parent-published PIT exclusions file; fail closed to ``{}``."""
    uid = os.getuid() if owner_uid is None else owner_uid
    try:
        raw = require_local_file_io().read_trusted_bytes(path, uid)
    except UntrustedFileError as exc:
        if not path.is_symlink() and not path.exists():
            return {}
        logger.warning(
            "engine_field_pit_exclusions_untrusted",
            extra={"path": str(path), "reason": str(exc)},
        )
        return {}
    if len(raw) > MAX_PIT_EXCLUSIONS_FILE_BYTES:
        logger.warning(
            "engine_field_pit_exclusions_oversized",
            extra={"path": str(path), "size": len(raw)},
        )
        return {}
    try:
        snapshot = _PitExclusionsSnapshot.model_validate_json(raw)
    except (ValidationError, ValueError) as exc:
        logger.warning(
            "engine_field_pit_exclusions_malformed",
            extra={"path": str(path), "error_type": type(exc).__name__},
        )
        return {}
    return {
        (record.field_name, record.instrument_id): record.pit_exclusion
        for record in snapshot.entries
    }


def read_pit_exclusions_from_env() -> dict[tuple[str, str], FieldPitExclusion]:
    """Read PIT exclusions from :data:`FIELD_PIT_EXCLUSIONS_FILE_ENV` when set, else ``{}``."""
    raw = (read_process_env(FIELD_PIT_EXCLUSIONS_FILE_ENV) or "").strip()
    if not raw:
        return {}
    path = Path(raw)
    if not path.is_absolute():
        logger.warning("engine_field_pit_exclusions_non_absolute", extra={"path": raw})
        return {}
    return read_pit_exclusions_file(path)
