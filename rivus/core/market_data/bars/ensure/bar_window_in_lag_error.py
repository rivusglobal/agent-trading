"""A backtest window ends inside the completeness lag, so its bars could still change."""

from __future__ import annotations

from datetime import datetime, timedelta


class BarWindowInLagError(ValueError):
    def __init__(
        self, description: str, window_end: datetime, as_of: datetime, lag: timedelta
    ) -> None:
        super().__init__(
            f"{description}: window ends {window_end.isoformat()}, inside the {lag} completeness "
            f"lag of {as_of.isoformat()} (latest complete end {(as_of - lag).isoformat()}); "
            "bars are not final, nothing was fetched or stored"
        )
