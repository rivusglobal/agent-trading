"""How an engine recognises an order of its own at a venue, from the client order id alone."""

from __future__ import annotations

import hashlib
from typing import Optional

from rivus.core.infra.process.env_hook import read_process_env

_TAG_CHARS = 12


def own_order_tag(engine_id: Optional[str] = None) -> str:
    """What every client order id this engine sends starts with: a digest of the engine id, which
    outlives the process and its machine. Empty for an engine run by hand without an id, whose
    orders only its saved state can prove."""
    resolved = (
        engine_id.strip()
        if engine_id is not None
        else (read_process_env("RIVUS_ENGINE_ID") or "").strip()
    )
    if not resolved:
        return ""
    return hashlib.sha256(f"engine:{resolved}".encode()).hexdigest()[:_TAG_CHARS]


def is_own_client_order_id(client_order_id: str, *, engine_id: Optional[str] = None) -> bool:
    tag = own_order_tag(engine_id)
    return tag != "" and client_order_id.startswith(tag)
