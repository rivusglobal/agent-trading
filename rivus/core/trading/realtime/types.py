"""Small value types and enums of ``rivus.core.trading.realtime``."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Callable

from rivus.core.trading.engine.proposal_port import EngineProposalPort


@dataclass(frozen=True)
class ConfirmWiring:
    """The engine's proposal port and the identity its proposals are keyed by."""

    port: EngineProposalPort
    user_id: str
    engine_id: str
    clock: Callable[[], datetime]
