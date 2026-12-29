"""Small value types and enums of ``rivus.core.backtesting.reproducibility``."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from rivus.core.backtesting.reproducibility.constant import UnstampedReason


@dataclass(frozen=True)
class NbaGameExclusion:
    """``instrument_id`` is the game's instrument id; ``reason`` is
    the logged cause; ``detail`` is the evidence behind a typed reason (e.g. the missing object
    keys of ``NO_STORED_OBJECT``), empty when the reason says it all."""

    instrument_id: str
    reason: str
    detail: str = ""


class StampAgentBackend(StrEnum):
    """Which agent backend drove the campaign a backtest ran for.

    The first three values equal ``AgentBackend``'s (pinned by a test);
    ``NOT_A_CAMPAIGN_RUN`` marks a non-campaign backtest. A campaign with no recorded
    backend is ``None``, never a member.
    """

    CLAUDE_AGENT_SDK = "claude_agent_sdk"
    GOOGLE_ADK = "google_adk"
    CLAUDE_CLI = "claude_cli"
    NOT_A_CAMPAIGN_RUN = "not_a_campaign_run"


@dataclass(frozen=True)
class UnstampedMarker:
    """``reason`` is required: an unstamped result must say why."""

    reason: UnstampedReason
