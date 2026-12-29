"""Materialize a user-authored ml_label source ref for the bounded child.

The ML trainer reads ``label_source_ref`` (a TargetCalculator label
transform) from immutable source storage and verifies the stored ``code_hash``
(defense against a mutated object store). The credentialed trainer process never
imports, instantiates or writes the code anywhere importable: the verified source
text is handed to ``bounded_user_ml_exec``, whose sandboxed child is the only
process that executes it.
"""

from __future__ import annotations

import hashlib
from typing import Protocol

from rivus.core.infra.wire_adapter import JsonMapping


class UserSourceReader(Protocol):
    """The owner's immutable source versions. Both reads refuse a ref outside
    ``owner_user_id``'s own partition before any store read."""

    def read_alpha_source_version_metadata(
        self, *, source_ref: str, owner_user_id: str
    ) -> JsonMapping: ...

    def materialize_alpha_source_version(
        self, *, source_ref: str, owner_user_id: str, expected_code_hash: str
    ) -> str: ...


def materialize_user_source(
    source_ref: str, *, owner_user_id: str, source_reader: UserSourceReader
) -> tuple[str, str]:
    """Return the hash-verified ``(source_code, class_name)`` for ``source_ref``.

    Reads the immutable metadata (class_name / code_hash), fetches the code body,
    and verifies the hash before returning. Raises on any mismatch. Never imports
    or executes the code.
    A ref outside the owner's partition or a malformed ref is refused before any store read; every
    user-source load for a job comes through here.
    """
    metadata = source_reader.read_alpha_source_version_metadata(
        source_ref=source_ref, owner_user_id=owner_user_id
    )
    class_name = str(metadata.get("class_name") or "").strip()
    code_hash = str(metadata.get("code_hash") or "").strip()
    if not class_name or not code_hash:
        raise ValueError(f"source ref {source_ref!r} metadata missing class_name/code_hash")
    source_code = source_reader.materialize_alpha_source_version(
        source_ref=source_ref,
        owner_user_id=owner_user_id,
        expected_code_hash=code_hash,
    )
    actual_hash = hashlib.sha256(source_code.encode("utf-8")).hexdigest()
    if actual_hash != code_hash:
        raise ValueError(
            f"user source hash mismatch for {source_ref!r}: {actual_hash} != {code_hash}"
        )
    return source_code, class_name
