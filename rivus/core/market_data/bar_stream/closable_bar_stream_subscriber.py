"""A ``BarStreamSubscriber`` that holds a broker connection and releases it on ``close``."""

from __future__ import annotations

from typing import Protocol

from rivus.core.market_data.bar_stream.bar.stream_subscriber import BarStreamSubscriber


class ClosableBarStreamSubscriber(BarStreamSubscriber, Protocol):
    def close(self) -> None: ...
