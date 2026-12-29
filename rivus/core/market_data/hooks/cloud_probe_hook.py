"""The artifact-store and cloud probes the entry point installs."""

from __future__ import annotations

from collections.abc import Callable

_artifact_store_probe: Callable[[], bool] | None = None
_gcp_cloud_probe: Callable[[], bool] | None = None
_maybe_azure_probe: Callable[[], bool] | None = None

_NOT_INSTALLED = (
    "{what} is not installed; "
    "the program's start-up code must install it "
    "(rivus.adapters.local.bootstrap.compose_local does)"
)


def set_artifact_store_probe(probe: Callable[[], bool]) -> None:
    """Install the probe that says whether this process has an artifact store configured."""
    global _artifact_store_probe
    _artifact_store_probe = probe


def require_artifact_store_configured() -> bool:
    """Whether an artifact store is configured; raises when no probe was installed."""
    if _artifact_store_probe is None:
        raise RuntimeError(_NOT_INSTALLED.format(what="artifact store probe"))
    return _artifact_store_probe()


def set_gcp_cloud_probe(probe: Callable[[], bool]) -> None:
    """Install the probe that says whether this process is declared to run on GCP."""
    global _gcp_cloud_probe
    _gcp_cloud_probe = probe


def require_cloud_is_gcp() -> bool:
    """Whether the declared cloud is GCP; raises when no probe was installed."""
    if _gcp_cloud_probe is None:
        raise RuntimeError(_NOT_INSTALLED.format(what="GCP cloud probe"))
    return _gcp_cloud_probe()


def set_maybe_azure_probe(probe: Callable[[], bool]) -> None:
    """Install the probe that says whether this process may be running on Azure."""
    global _maybe_azure_probe
    _maybe_azure_probe = probe


def require_cloud_may_be_azure() -> bool:
    """Whether this process may be on Azure; raises when no probe was installed."""
    if _maybe_azure_probe is None:
        raise RuntimeError(_NOT_INSTALLED.format(what="possible-Azure probe"))
    return _maybe_azure_probe()
