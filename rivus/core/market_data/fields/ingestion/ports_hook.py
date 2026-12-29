"""The process-wide ingestion ports the entry point installs for library callers.

``prewarm_field_data`` runs deep inside closure materialization, far from any entry point
that could pass ports down. The entry point installs them once at process start
(``compose``) and the library reads them through :func:`require_ingestion_ports`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from rivus.core.market_data.fields.ingestion.source_manifest import IngestionPorts

_ports: IngestionPorts | None = None


def set_ingestion_ports(ports: IngestionPorts) -> None:
    """Install the ports every ``IngestionContext`` built by library code carries."""
    global _ports
    _ports = ports


def require_ingestion_ports() -> IngestionPorts:
    """The installed ports; raises when this process never installed them."""
    if _ports is None:
        raise RuntimeError(
            "ingestion ports are not installed; the program's start-up code must install them"
        )
    return _ports
