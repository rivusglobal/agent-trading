"""Send-time loss-guard persistence fence for live engines.

A sandboxed engine child holds no store credentials; before a live order leaves the process,
``LossGuardFencedAdmission`` hands the current loss-guard state through a process-installed
``LossGuardSyncPort`` seam (implemented in ``rivus.adapters.local.loss_guard_sync_client``),
waits for durable persistence, and refuses new risk with
``OrderDeclineReason.LOSS_GUARD_STATE_UNSAVED`` on any failure, timeout, broken link, or
stopped/close-only state. Reduce-only exits attempt a best-effort synchronous push and are never
blocked by a store outage.
"""

from __future__ import annotations

import logging
from typing import Callable, Final, Mapping, Optional, Protocol

from rivus.core.contracts.types import OrderDeclineReason
from rivus.core.trading.engine.orders.admission import OrderAdmissionGate, OrderAdmissionRequest

logger = logging.getLogger(__name__)

LOSS_GUARD_SYNC_FD_ENV: Final = "RIVUS_LOSS_GUARD_SYNC_FD"
LOSS_GUARD_SYNC_REQUIRED_ENV: Final = "RIVUS_LOSS_GUARD_SYNC_REQUIRED"
LOSS_GUARD_SYNC_TIMEOUT_SECS: Final = 5.0
LOSS_GUARD_SYNC_MAX_FRAME_BYTES: Final = 256 * 1024
LOSS_GUARD_SYNC_MAX_JSON_DEPTH: Final = 32
LOSS_GUARD_SYNC_MIN_FD: Final = 3
LOSS_GUARD_SYNC_MAX_FD: Final = (1 << 31) - 1
_MAX_FD_TEXT_LEN: Final = 12
_NEW_RISK_BLOCK_KEYS: Final[tuple[str, ...]] = (
    "close_only",
    "overall_stopped",
    "daily_stopped",
)


class LossGuardSyncUnavailableError(RuntimeError):
    """The parent persistence link failed, timed out, returned an error, or was not wired."""


class LossGuardSyncPort(Protocol):
    """Synchronous pre-send persistence sink for live loss-guard state."""

    def persist(self, state: Mapping[str, object]) -> None:
        """Durably persist ``state``, raising ``LossGuardSyncUnavailableError`` on failure."""
        ...


class ClosableLossGuardSyncPort(LossGuardSyncPort, Protocol):
    """A ``LossGuardSyncPort`` that owns an underlying descriptor closed on engine drain."""

    def close(self) -> None:
        """Release the underlying sync channel; safe to call more than once."""
        ...


LossGuardSyncOpener = Callable[[int], ClosableLossGuardSyncPort]
_loss_guard_sync_opener: Optional[LossGuardSyncOpener] = None


def set_loss_guard_sync_opener(opener: LossGuardSyncOpener) -> None:
    """Install this process's opener for an inherited loss-guard sync descriptor."""
    global _loss_guard_sync_opener
    _loss_guard_sync_opener = opener


def require_loss_guard_sync_opener() -> LossGuardSyncOpener:
    """Return the installed descriptor opener, raising when never configured."""
    if _loss_guard_sync_opener is None:
        raise RuntimeError(
            "loss-guard sync opener is not installed; "
            "the program's start-up code must install it "
            "(rivus.adapters.local.bootstrap.compose_local does)"
        )
    return _loss_guard_sync_opener


def parse_loss_guard_sync_fd(raw_fd: str) -> int:
    """Parse and range-check an inherited descriptor number from an env string."""
    cleaned = raw_fd.strip()
    if not cleaned or len(cleaned) > _MAX_FD_TEXT_LEN:
        raise LossGuardSyncUnavailableError(
            f"{LOSS_GUARD_SYNC_FD_ENV} must be a valid integer fd, got {raw_fd!r}"
        )
    try:
        fd = int(cleaned, 10)
    except ValueError as exc:
        raise LossGuardSyncUnavailableError(
            f"{LOSS_GUARD_SYNC_FD_ENV} must be an integer fd, got {raw_fd!r}"
        ) from exc
    if fd < LOSS_GUARD_SYNC_MIN_FD or fd > LOSS_GUARD_SYNC_MAX_FD:
        raise LossGuardSyncUnavailableError(
            f"loss-guard sync fd {fd} must be in "
            f"[{LOSS_GUARD_SYNC_MIN_FD}, {LOSS_GUARD_SYNC_MAX_FD}]"
        )
    return fd


def loss_guard_sync_from_env(
    fd_value: Optional[str],
    required_value: Optional[str],
) -> tuple[Optional[ClosableLossGuardSyncPort], bool]:
    """Build ``(client, required)`` from process env; fails closed when required without an fd."""
    required = bool((required_value or "").strip())
    raw_fd = (fd_value or "").strip()
    if not raw_fd:
        if required:
            raise LossGuardSyncUnavailableError(
                f"{LOSS_GUARD_SYNC_REQUIRED_ENV} is set without {LOSS_GUARD_SYNC_FD_ENV}"
            )
        return None, False
    fd = parse_loss_guard_sync_fd(raw_fd)
    return require_loss_guard_sync_opener()(fd), True


def _state_blocks_new_risk(state: Mapping[str, object]) -> bool:
    """Return True if any stop/close-only flag is True or a non-bool unexpected value."""
    for key in _NEW_RISK_BLOCK_KEYS:
        if key not in state:
            continue
        value = state[key]
        if not isinstance(value, bool) or value:
            return True
    return False


class LossGuardFencedAdmission:
    """An ``OrderAdmissionGate`` that syncs loss-limit state before any live order leaves."""

    def __init__(
        self,
        inner: OrderAdmissionGate,
        sync: Optional[LossGuardSyncPort],
        *,
        required: bool = False,
        state_provider: Optional[Callable[[], Mapping[str, object]]] = None,
    ) -> None:
        self._inner = inner
        self._sync = sync
        self._required = required
        self._state_provider = state_provider

    def bind_state_provider(self, provider: Callable[[], Mapping[str, object]]) -> None:
        """Bind the engine's live loss-guard state reader."""
        self._state_provider = provider

    def admit(self, request: OrderAdmissionRequest) -> Optional[OrderDeclineReason]:
        if self._sync is None and not self._required:
            return self._inner.admit(request)
        if request.reduce_only:
            self._best_effort_sync_exit(request)
            return self._inner.admit(request)
        if self._sync is None or self._state_provider is None:
            logger.error(
                "live_order_refused_loss_guard_unwired",
                extra={"instrument_id": request.instrument_id},
            )
            return OrderDeclineReason.LOSS_GUARD_STATE_UNSAVED
        state = dict(self._state_provider())
        if _state_blocks_new_risk(state):
            logger.warning(
                "live_order_refused_loss_guard_stopped",
                extra={"instrument_id": request.instrument_id},
            )
            return OrderDeclineReason.LOSS_GUARD_STATE_UNSAVED
        payload = {**state, "server_synced": True}
        try:
            self._sync.persist(payload)
        except LossGuardSyncUnavailableError as exc:
            logger.exception(
                "live_order_refused_loss_guard_unsaved",
                extra={"instrument_id": request.instrument_id, "reason": str(exc)},
            )
            return OrderDeclineReason.LOSS_GUARD_STATE_UNSAVED
        return self._inner.admit(request)

    def _best_effort_sync_exit(self, request: OrderAdmissionRequest) -> None:
        if self._sync is None or self._state_provider is None:
            return
        payload = {**dict(self._state_provider()), "server_synced": True}
        try:
            self._sync.persist(payload)
        except LossGuardSyncUnavailableError as exc:
            logger.exception(
                "live_exit_loss_guard_sync_failed",
                extra={"instrument_id": request.instrument_id, "reason": str(exc)},
            )
