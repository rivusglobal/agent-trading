"""Small value types of ``rivus.core.infra.scheduling``."""

from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum

from rivus.core.infra.errors import WrongTypeValueError


class CampaignKind(StrEnum):
    """The research campaign families; declaration order is the order billing lists their quotas."""

    ALPHA = "alpha"
    STRATEGY = "strategy"
    ML = "ml"

    @classmethod
    def of(cls, record: Mapping[str, object]) -> CampaignKind:
        """The kind a campaign row declares in its ``mode``; a row without one raises."""
        mode = record["mode"]
        if not isinstance(mode, str):
            raise WrongTypeValueError(f"{mode!r} is not a valid {cls.__name__}")
        return cls(mode)
