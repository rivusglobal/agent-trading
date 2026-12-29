"""Low-rate ``engine_resource_usage`` log line: peak RSS and CPU seconds of this engine process."""

from __future__ import annotations

import logging
import resource
import sys
import time
from datetime import datetime

from rivus.core.trading.realtime.constant import MACOS_PLATFORM, RU_MAXRSS_LINUX_UNIT_BYTES

logger = logging.getLogger(__name__)


def peak_rss_bytes() -> int:
    """High-water resident set size of this process in bytes."""
    maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return maxrss if sys.platform == MACOS_PLATFORM else maxrss * RU_MAXRSS_LINUX_UNIT_BYTES


def emit_engine_resource_usage(engine_id: str, now: datetime) -> None:
    """Log peak RSS and cumulative CPU seconds (user+sys, all threads) of this process."""
    logger.info(
        "engine_resource_usage",
        extra={
            "engine_id": engine_id,
            "peak_rss_bytes": peak_rss_bytes(),
            "cpu_seconds": time.process_time(),
            "at": now.isoformat(),
        },
    )
