"""Resolve the owning user id from a trading config (library core)."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from rivus.core.infra.config.rivus_config import RivusConfig


def resolve_config_user_id(config: RivusConfig) -> str:
    """The owning user id: ``config.user_id``, else ``strategy_registry_user_id``, stripped;
    ``""`` when neither is set (callers decide whether that is an error).
    """
    return str(config.user_id or config.strategy_registry_user_id or "").strip()
