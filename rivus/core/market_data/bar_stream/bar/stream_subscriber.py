"""The consuming side of a bar stream. Broker-agnostic: no broker library is imported
here."""

from __future__ import annotations

from typing import Protocol

from rivus.core.market_data.bar_stream.bar.stream_subscription import BarStreamSubscription
from rivus.core.market_data.bar_stream.subscription_request import SubscriptionRequest


class BarStreamSubscriber(Protocol):
    def open(self, request: SubscriptionRequest) -> BarStreamSubscription:
        """Open a read. The server filters to the requested streams; the engine never sees the
        rest."""
        ...
