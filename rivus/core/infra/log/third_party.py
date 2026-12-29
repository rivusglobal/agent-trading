"""Process-start log hygiene: demote third-party loggers that log request headers.

Every process entry calls ``quiet_third_party_loggers()`` first (pinned by
``tests/architecture/test_process_entries_install_hooks.py``). Stdlib only, so every
ring and the sandboxed child can call it. ``RIVUS_LOGGER_LEVELS`` still wins.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Final

QUIET_THIRD_PARTY_LOGGERS: Final[Mapping[str, int]] = {
    "azure.core.pipeline.policies.http_logging_policy": logging.WARNING,
    "azure.storage": logging.WARNING,
    "azure.identity": logging.WARNING,
}


def quiet_third_party_loggers() -> None:
    """Demote ``QUIET_THIRD_PARTY_LOGGERS``. Idempotent."""
    for logger_name, level in QUIET_THIRD_PARTY_LOGGERS.items():
        logging.getLogger(logger_name).setLevel(level)
