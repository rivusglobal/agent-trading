"""Start-time refusal of configurations a confirm-mode engine cannot honour."""

from rivus.core.trading.engine.confirm.errors import ConfirmLaunchRefusedError


def validate_confirm_launch(*, protective_stops_enabled: bool, market_exits_enabled: bool) -> None:
    """Raise one :class:`ConfirmLaunchRefusedError` naming every reason the engine must not start.

    Protective stops and market exits would reach the gate as STOP and MARKET orders, which
    confirm mode declines."""
    reasons: list[str] = []
    if protective_stops_enabled:
        reasons.append("protective stops are not supported in confirm mode")
    if market_exits_enabled:
        reasons.append("market exits are not supported in confirm mode")
    if reasons:
        raise ConfirmLaunchRefusedError("; ".join(reasons))
