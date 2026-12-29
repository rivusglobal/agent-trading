"""The failure text the parent shows its untrusted child."""

from __future__ import annotations

from rivus.core.market_data.bar_stream.constant import BAR_STREAM_MAX_FAILURE_CHARS
from rivus.core.market_data.errors.code import stored_class_name


def failure_text(stage: str, error: BaseException) -> str:
    """``stage`` and the error's class name only, cut to the frame's limit.

    The error's own text is withheld on purpose: it can carry broker addresses or secret names
    the child has no need to see. The parent logs the full text.
    """
    return f"{stage}: {stored_class_name(error)}"[:BAR_STREAM_MAX_FAILURE_CHARS]
