"""Deployment environment (RIVUS_ENV) and the live-order environment guard.

Single source of truth for the deployment-mode gate. ``validate`` (the
moto-backed local dev profile) is the only mode where security-relevant
conveniences — a transient per-process server secret, localhost CORS
defaults, and interactive API docs — are acceptable. Every other value
(``staging``, ``prod``, an unrecognised string, OR an UNSET variable) is
treated as a production-like deployment and must be configured explicitly.

Two fail-closed gates read this variable, in opposite directions for an UNSET
value. Dev conveniences (above) are OFF unless RIVUS_ENV is explicitly
``validate``, so a deployment that loses the variable keeps the mandatory-secret
and empty-CORS gates (local dev stacks export ``validate``). Real-world
side effects, including every live-venue order path, are ON only for ``prod`` or
``staging`` (``OUTBOUND_DELIVERY_ENVS``), so an unset variable is NOT treated as
production for them: ``require_deployed_env_for`` refuses.
"""

from collections.abc import Callable
from enum import StrEnum
from typing import Final

RIVUS_ENV_VAR: Final[str] = "RIVUS_ENV"


class RivusEnv(StrEnum):
    """Recognised RIVUS_ENV deployment modes."""

    VALIDATE = "validate"
    STAGING = "staging"
    PROD = "prod"


_reader: Callable[[], str] | None = None


def set_rivus_env_reader(reader: Callable[[], str]) -> None:
    """Install the process's reader of the raw RIVUS_ENV value (lower-cased, ``""`` when unset)."""
    global _reader
    _reader = reader


def get_rivus_env() -> str:
    """Return the raw RIVUS_ENV value (lower-cased), or ``""`` when unset.

    An UNSET variable resolves to the empty string — NOT ``validate`` — so that
    a deployment which forgets to set RIVUS_ENV fails toward production rather
    than silently unlocking dev conveniences. Callers that need the dev gate
    must set RIVUS_ENV explicitly (local dev stacks set ``validate``). The value
    is read by the installed reader
    (``rivus.entry.compose.compose``);
    a process that never installed one raises.
    """
    if _reader is None:
        raise RuntimeError(
            "RIVUS_ENV reader is not installed; "
            "the program's start-up code must install it "
            "(rivus.adapters.local.bootstrap.compose_local does)"
        )
    return _reader()


# The only RIVUS_ENV values a deployed process receives. Real-world side effects
# (outbound notifications, billing calls, and live broker/venue order submission via
# ``require_deployed_env_for``) are enabled ONLY for these; an unset,
# ``local``, ``validate`` or mistyped value leaves them off.
OUTBOUND_DELIVERY_ENVS: Final[frozenset[str]] = frozenset(
    {RivusEnv.PROD.value, RivusEnv.STAGING.value}
)


def outbound_delivery_enabled() -> bool:
    """True only when RIVUS_ENV is an allowlisted deployed value (fail-closed)."""
    return get_rivus_env() in OUTBOUND_DELIVERY_ENVS


def require_deployed_env_for(what: str) -> None:
    """Raise unless RIVUS_ENV is a deployed value; guards live-capital entry points.

    A developer shell on a local stack must not build a live venue adapter or run a
    manual order script from ambient credentials.
    """
    if not outbound_delivery_enabled():
        raise RuntimeError(
            f"{what} refused: RIVUS_ENV={get_rivus_env()!r} is not a deployed "
            f"environment {sorted(OUTBOUND_DELIVERY_ENVS)}"
        )
