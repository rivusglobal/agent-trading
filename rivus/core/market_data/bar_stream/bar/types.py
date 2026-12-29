"""Small value types and enums of ``rivus.core.market_data.bar_stream.bar``."""

from __future__ import annotations

from enum import Enum, StrEnum
from typing import Final


class BarSource(StrEnum):
    """Selected explicitly in config. There is no runtime fallback between members."""

    ENGINE_BUILT = "engine_built"
    # The NATS bar stream. Dark: nothing consumes it yet, and a realtime
    # run that selects it is refused (RealtimeRunner.run) rather than built as ENGINE_BUILT.
    SHARED_STREAM = "shared_stream"
    # Removed: kept only so a stored config naming it fails with BarSourceRemovedError.
    SHARED_STORE = "shared_store"


# Every member a config may select; SHARED_STORE is kept only to refuse stored configs naming it.
SELECTABLE_BAR_SOURCES: Final[tuple[BarSource, ...]] = tuple(
    source for source in BarSource if source is not BarSource.SHARED_STORE
)


class BarStreamFrameKind(Enum):
    """The wire value is the single kind byte; values are never reused."""

    REQUEST = 1  # child -> parent, once
    STATUSES = 2  # parent -> child, once, the answer to the request
    ENTRY = 3  # parent -> child: a bar, watermark, retirement or claim
    CAUGHT_UP = 4  # parent -> child, once: retained history is fully delivered
    FAILURE = 5  # parent -> child: the parent's read failed; text only
