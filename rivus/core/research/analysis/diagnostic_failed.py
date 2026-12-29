"""Typed marker stored in the summary in place of a secondary diagnostic block that
errored (status, fixed reason, error type name; never exception text).

One block never discards a completed backtest. Only typed per-block input errors are
caught; ``UniverseTooPartialError`` and bugs propagate.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TypeVar

from rivus.core.market_data.errors.code import stored_class_name
from rivus.core.research.analysis.constant import DIAGNOSTIC_FAILED_STATUS, DiagnosticFailureReason
from rivus.core.research.analysis.errors import DiagnosticInputError

logger = logging.getLogger(__name__)

T = TypeVar("T")


@dataclass(frozen=True)
class DiagnosticFailed:
    reason: DiagnosticFailureReason
    error_type: str

    def to_block(self) -> dict[str, str]:  # backtest summary boundary
        return {
            "status": DIAGNOSTIC_FAILED_STATUS,
            "reason": self.reason.value,
            "error_type": self.error_type,
        }


def is_failed_block(block: object) -> bool:
    """True for a stored block that is a :class:`DiagnosticFailed` marker."""
    return isinstance(block, Mapping) and block.get("status") == DIAGNOSTIC_FAILED_STATUS


def build_guarded(name: str, build: Callable[[], T]) -> T | DiagnosticFailed:
    """``build()``, or the failed marker (one bounded ERROR log) on a :class:`DiagnosticInputError`.

    The closed set is that one typed error. Any other exception, including a plain ``ValueError``,
    is a bug and propagates. Not used for the position-outcome block: once a lifecycle was
    skipped, a failure there leaves the skip fraction unknown, so it raises as before.
    """
    try:
        return build()
    except DiagnosticInputError as error:
        failed = DiagnosticFailed(
            DiagnosticFailureReason.INVALID_BLOCK_INPUT, stored_class_name(error)
        )
    logger.error(
        "diagnostic_block_failed",
        extra={"block": name, "reason": failed.reason.value, "error_type": failed.error_type},
    )
    return failed
