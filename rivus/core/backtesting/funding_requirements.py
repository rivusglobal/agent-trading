"""Single source of truth for backtest funding-data requirements.

Shared by the executor and the parent's sandbox prewarm so their funding rule and window can never
diverge.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Mapping

from rivus.core.infra.storage.block_field import require_mapping, stored_list
from rivus.core.market_data.bars.bar_builder import Frequency
from rivus.core.market_data.funding_types import MAX_FUNDING_SETTLEMENT_GAP_HOURS
from rivus.core.market_data.trading_calendar import (
    is_calendar_bound_instrument,
    last_expected_session,
    resolve_market_calendar,
)
from rivus.core.research.features.bar.grid import BarGrid
from rivus.core.trading.engine.config import VALID_FREQUENCIES
from rivus.core.trading.engine.perp_funding import is_funded_perp

if TYPE_CHECKING:
    from rivus.core.infra.config.rivus_config import RivusConfig

# Strategies that inherently need funding data regardless of strategy_params.
_FUNDING_STRATEGIES = frozenset({"funding_velocity_cs", "funding_rate_carry"})

_FREQUENCY_UNIT_SECONDS: dict[str, int] = {"s": 1, "m": 60, "h": 3600, "d": 86400}


def _frequency_token_to_seconds(token: str) -> int:
    """Parse a ``<count><unit>`` bar frequency token (e.g. ``15s``, ``1h``) to seconds."""
    if len(token) < 2 or not token[:-1].isdigit() or token[-1] not in _FREQUENCY_UNIT_SECONDS:
        raise ValueError(f"unparseable bar frequency token: {token!r}")
    return int(token[:-1]) * _FREQUENCY_UNIT_SECONDS[token[-1]]


# Seconds-per-bar for EVERY canonical bar frequency, derived mechanically from
# ``rivus.core.trading.engine.engine.config.VALID_FREQUENCIES`` (the single source of truth) so
# the map structurally cannot drift in either direction — a new legal frequency is
# picked up automatically, and no non-canonical token can sneak in. Fail-loud on an
# unrecognized token (no silent default) so a wrong warmup slack never goes unnoticed.
_FREQUENCY_SECONDS: dict[str, int] = {
    freq: _frequency_token_to_seconds(freq) for freq in VALID_FREQUENCIES
}


def config_needs_funding(strategy_name: str, strategy_params: Mapping[str, object]) -> bool:
    """Return True iff a backtest config needs funding-rate data."""
    if strategy_name in _FUNDING_STRATEGIES or _params_need_funding(strategy_params):
        return True
    sub_configs = stored_list(strategy_params.get("sub_strategy_configs", []))
    for raw in sub_configs:
        sub_config = require_mapping(raw, "sub_strategy_configs")
        if sub_config.get("strategy_name") in _FUNDING_STRATEGIES:
            return True
        if _params_need_funding(require_mapping(sub_config.get("params", {}), "params")):
            return True
    return False


def _params_need_funding(params: Mapping[str, object]) -> bool:
    weight = params.get("funding_blend_weight")
    if weight:
        if not isinstance(weight, (int, float)):
            raise TypeError("funding_blend_weight must be a number")
        if weight > 0:
            return True
    return bool(params.get("funding_dispersion_gate_enabled"))


def resolve_backtest_window(config: "RivusConfig") -> tuple[datetime, datetime]:
    """The UTC ``(start, end)`` window a backtest uses for bar and funding fetches (shared by
    ``BacktestExecutor.run`` and the parent prewarm).

    Without both ``backtest_start``/``end`` it is the trailing 90 days.
    """
    if config.backtest_start and config.backtest_end:
        start = datetime.fromisoformat(config.backtest_start).replace(tzinfo=timezone.utc)
        end = datetime.fromisoformat(config.backtest_end).replace(tzinfo=timezone.utc)
    else:
        end = datetime.now(timezone.utc)
        start = end - timedelta(days=90)
    return start, end


def charged_perp_instruments(config: "RivusConfig") -> tuple[str, ...]:
    """Instruments whose funding is charged when ``config.charge_perp_funding`` is set."""

    return tuple(i for i in config.instruments if is_funded_perp(i))


def resolve_perp_funding_window(config: "RivusConfig") -> tuple[datetime, datetime]:
    """Funding settlement window: the backtest window plus one maximum settlement interval
    before it, so a position opened at the start finds its prior settlement. Shared with
    the parent prewarm so cache keys match.
    """

    start, end = resolve_backtest_window(config)
    return start - timedelta(hours=MAX_FUNDING_SETTLEMENT_GAP_HOURS), end


def resolve_backtest_prewarm_window(
    config: "RivusConfig",
    frequency: str,
    warmup_bars: int,
    *,
    instrument_id: str,
) -> tuple[datetime, datetime]:
    """Derive the bounded ``(start, end)`` window a backtest's bar PREWARM should fetch.

    :func:`resolve_backtest_window` extended back by ``warmup_bars`` of ``frequency``, so a
    cold-store backfill fetches only the backtest plus warmup, not the 3-year default. Raises on
    an unrecognized frequency. ``warmup_bars`` is the strategy's own per-frequency declaration
    (``resolve_warmup_bars_by_frequency``), an argument so no scalar default can creep back.

    ``instrument_id`` selects the calendar. When ``backtest_batch_flat_at_boundary_required`` is
    set and it is one of ``config.reference_instrument_ids()``, ``end`` also extends one bar: the
    flat-at-boundary check fetches the bar ending at ``end`` outside the ``[start, end)`` replay
    fetch, and under ``RIVUS_BAR_NO_BACKFILL`` the sandboxed child would otherwise fail with a
    false "parent coverage bug" (typically on a batch's final window).
    """
    if frequency not in _FREQUENCY_SECONDS:
        raise ValueError(
            f"resolve_backtest_prewarm_window: unsupported frequency {frequency!r}; "
            f"expected one of {sorted(_FREQUENCY_SECONDS)}"
        )
    if warmup_bars < 0:
        raise ValueError(
            f"resolve_backtest_prewarm_window: warmup_bars must be non-negative, "
            f"got {warmup_bars} for frequency {frequency!r}"
        )
    start, end = resolve_backtest_window(config)
    if (
        config.backtest_batch_flat_at_boundary_required
        and instrument_id in config.reference_instrument_ids()
    ):
        end = end + timedelta(seconds=_FREQUENCY_SECONDS[frequency])
    return warmup_start_before(start, instrument_id, frequency, warmup_bars), end


def warmup_start_before(
    start: datetime, instrument_id: str, frequency: str, warmup_bars: int
) -> datetime:
    """The instant ``warmup_bars`` bars of ``frequency`` before ``start`` (sessions for 1d).

    A calendar-bound daily instrument steps back sessions, never calendar days.
    """
    if warmup_bars and frequency == "1d" and is_calendar_bound_instrument(instrument_id):
        return _session_warmup_start(instrument_id, start, warmup_bars)
    return start - timedelta(seconds=_FREQUENCY_SECONDS[frequency] * warmup_bars)


def _session_warmup_start(instrument_id: str, start: datetime, warmup_bars: int) -> datetime:
    """Start of the ``warmup_bars`` daily sessions whose bar ends before ``start``.

    A daily bar is stamped at session UTC midnight and ends a day later, so warm-up is
    sessions on or before ``start - 1 day``, counted on the exchange calendar.
    """
    last_warmup_session = last_expected_session(
        instrument_id, start - timedelta(days=1, microseconds=1)
    )
    grid = BarGrid(Frequency.D_1, resolve_market_calendar(instrument_id))
    return grid.points_ending_at(last_warmup_session, warmup_bars)[0]
