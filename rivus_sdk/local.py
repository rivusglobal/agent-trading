"""Names for code that runs on your own machine: they write files and load local adapters.

Kept out of ``rivus_sdk`` itself, so importing that loads no adapter and submitted strategy code
cannot reach a file writer.
"""

import importlib

from rivus.adapters.local.rfc3161 import stamp_decision_log
from rivus.adapters.local.storage.decision_log_store import AppendOnlyDecisionLog
from rivus.core.contracts.decision_log import (
    AgentDecision,
    DecisionAction,
    hash_prompt,
    verify_decision_log_chain,
)

__all__ = [
    "AgentDecision",
    "AppendOnlyDecisionLog",
    "DecisionAction",
    "compose_local",
    "hash_prompt",
    "stamp_decision_log",
    "verify_decision_log_chain",
]


def compose_local() -> None:
    """Set up the local adapters. Only this call loads the vendor packages."""
    importlib.import_module("rivus.adapters.local.bootstrap").compose_local()
