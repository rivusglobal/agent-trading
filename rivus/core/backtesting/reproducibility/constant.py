"""Constants for the reproducibility stamp (single source of truth)."""

from __future__ import annotations

from enum import StrEnum
from typing import Final

from rivus.core.market_data.closure.types import DataManifestStatus

#: Key under which the stamp rides the persisted backtest result summary and
#: the projected ``get_backtest_job`` result.
REPRODUCIBILITY_STAMP_SUMMARY_KEY: Final[str] = "reproducibility_stamp"

#: Key under which a result that legitimately carries NO stamp records why.
REPRODUCIBILITY_UNSTAMPED_SUMMARY_KEY: Final[str] = "reproducibility_unstamped_reason"


#: Campaign-record field the campaign driver (Product) writes with the session's backend.
#: Product owns the writer (``rivus.application.research.campaigns.driver.agent_backend``); Private
# cannot import
#: that Product-only module at module scope (the wheel ships without it), so the name is
#: repeated here and ``tests/rivus/test_job_agent_backend.py`` pins the two equal.
DRIVER_AGENT_BACKEND_FIELD: Final[str] = "driver_agent_backend"

#: Job-record field Product's backtest route stamps (see ``DRIVER_AGENT_BACKEND_FIELD``).
JOB_AGENT_BACKEND_FIELD: Final[str] = "agent_backend"


class UnstampedReason(StrEnum):
    """Why a persisted result has no ReproducibilityStamp (an explicit marker, never silence)."""

    #: The MLB WPA harness is driven by a raw config dict; no ``RivusConfig`` exists to stamp from.
    #: The net-isolated sandbox child cannot resolve a ``CloudProfile``; the trusted parent
    #: stamps the manifest it uploads (``_enrich_backtest_result_summary``).
    SANDBOX_CHILD_PARENT_STAMPS = "sandbox_child_parent_stamps"


__all__ = [
    "REPRODUCIBILITY_STAMP_SUMMARY_KEY",
    "REPRODUCIBILITY_UNSTAMPED_SUMMARY_KEY",
    "DataManifestStatus",
    "UnstampedReason",
]
