"""Write resolved inline alpha sources and their pin map for the engine child.

Runs in the trusted parent. The files and ``pins.json`` are exactly what
:class:`~rivus.core.strategies.pipeline.alpha.types.AlphaSourcePins` reads and
:class:`~rivus.core.strategies.pipeline.alpha_source_loader.AlphaSourceLoader` verifies.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

from rivus.core.market_data.local_file_io import require_local_file_io
from rivus.core.strategies.pipeline.constant import (
    ALPHA_CODE_HASH_PATTERN,
    ALPHA_SOURCE_PINS_FILENAME,
)
from rivus.core.strategies.pipeline.inline.types import InlineAlphaSource


def write_inline_alpha_sources(sources: Sequence[InlineAlphaSource], root: Path) -> None:
    """Stage ``sources`` under ``root``. A no-op for an empty sequence (nothing is created)."""
    if not sources:
        return
    for source in sources:
        if not ALPHA_CODE_HASH_PATTERN.fullmatch(source.code_hash):
            raise ValueError(
                f"alpha {source.alpha_id} code_hash must be 64 lowercase hex characters, "
                f"got {source.code_hash!r}"
            )
    file_port = require_local_file_io()
    file_port.make_parent_dir(root / ALPHA_SOURCE_PINS_FILENAME)
    alphas: dict[str, dict[str, str | int]] = {}
    for source in sources:
        file_name = f"{source.code_hash}.py"
        file_port.write_bytes(root / file_name, source.code.encode("utf-8"))
        alphas[source.alpha_id] = {
            "file": file_name,
            "class_name": source.class_name,
            "code_hash": source.code_hash,
            "lookback_bars": source.lookback_bars,
        }
    file_port.write_bytes(
        root / ALPHA_SOURCE_PINS_FILENAME, json.dumps({"alphas": alphas}).encode("utf-8")
    )
