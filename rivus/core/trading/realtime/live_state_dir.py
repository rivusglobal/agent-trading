"""Where a venue-routed (live or confirm) engine keeps its trade log and order files."""

from __future__ import annotations

from pathlib import Path

from rivus.core.infra.process.env_hook import read_process_env
from rivus.core.market_data.paths import engine_state_dir
from rivus.core.trading.realtime import constant as realtime_constant

_TRADE_LOG = "trades.wal"


class LiveStateNotMovedError(RuntimeError):
    """A trade log sits only in the folder this engine no longer reads."""


def live_state_dir(strategy_name: str) -> Path:
    """The engine id's own folder, which the parent process copies to the server, or the
    by-strategy folder of an engine run by hand without an id.

    Raises:
        LiveStateNotMovedError: the by-strategy folder holds a trade log and the engine's own
            folder holds none, so starting would forget that book.
    """
    by_strategy = Path(realtime_constant.LIVE_STATE_DIR) / strategy_name
    engine_id = (read_process_env("RIVUS_ENGINE_ID") or "").strip()
    if not engine_id:
        return by_strategy
    state_dir = engine_state_dir(engine_id)
    if (by_strategy / _TRADE_LOG).exists() and not (state_dir / _TRADE_LOG).exists():
        raise LiveStateNotMovedError(
            f"the trade log of {strategy_name!r} is in {by_strategy.resolve()}, but this engine "
            f"keeps its state in {state_dir}. If the log is this engine's book, move the folder's "
            "files there; if it is an older engine's, move it away. Then start again."
        )
    return state_dir
