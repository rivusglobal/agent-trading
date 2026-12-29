"""A remote ESPN event id is data, not a path: validate it, then build the cache path under the
root."""

from __future__ import annotations

import re
from pathlib import Path

from rivus.adapters.espn.market_data.constant import ESPN_EVENT_ID_MAX_DIGITS

_EVENT_ID_RE = re.compile(rf"[0-9]{{1,{ESPN_EVENT_ID_MAX_DIGITS}}}")  # ASCII only: never ``\d``
_GAME_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")


def is_valid_espn_event_id(value: object) -> bool:
    return isinstance(value, str) and _EVENT_ID_RE.fullmatch(value) is not None


def require_game_date(value: str) -> str:
    """``YYYY-MM-DD`` exactly (it names ``scoreboard/<date>.json``)."""
    if not isinstance(value, str) or _GAME_DATE_RE.fullmatch(value) is None:
        raise ValueError(f"game date must be YYYY-MM-DD, got {value!r}")
    return value


def summary_cache_path(cache_dir: Path, event_id: str) -> Path:
    """``<cache_dir>/summary/<event_id>.json``, refused unless the id is valid and the resolved
    path stays inside the resolved ``summary`` directory (a symlinked directory cannot escape)."""
    if not is_valid_espn_event_id(event_id):
        raise ValueError(f"not a valid ESPN event id: {event_id!r}")
    cache_root = cache_dir.resolve()
    root = (cache_root / "summary").resolve()
    path = (root / f"{event_id}.json").resolve()
    if root != cache_root / "summary" or not path.is_relative_to(root):
        raise ValueError(f"ESPN summary path {path} escapes {cache_root}")
    return path
