"""Errors of ``rivus.core.backtesting``."""

from __future__ import annotations

from rivus.core.market_data.bar_stream.trade_print_screen import safe_log_text


class WarmupDeficitError(RuntimeError):
    """Fewer non-primary bars were seeded than a strategy's ``required_warmup_bars()`` declares."""

    def __init__(
        self,
        strategy_name: str,
        instrument_id: str,
        frequency: str,
        declared: int,
        actual: int,
    ) -> None:
        self.strategy_name = strategy_name
        self.instrument_id = instrument_id
        self.frequency = frequency
        self.declared = declared
        self.actual = actual
        super().__init__(
            f"Strategy {safe_log_text(strategy_name)} declares {declared} required_warmup_bars() "
            f"for {safe_log_text(instrument_id)} @ {safe_log_text(frequency)}, but only {actual} "
            "bar(s) were "
            "seeded into replay at first evaluation. This means the widened "
            "prewarm/replay-seed fetch could not deliver the declared depth (real "
            "history shorter than declared, or a prewarm/materialize gap) — "
            "refusing to run a backtest that would silently starve this strategy's "
            "own declared warmup requirement. There is no config opt-out for this "
            "check (it exists to remove exactly this class of silent "
            "truncation)."
        )
