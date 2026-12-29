"""Regression tests for engine DataContext undeclared vs unknown field coverage reasons."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from decimal import Decimal

import pytest

from rivus.adapters.espn.constant import ESPN_ODDS_OPEN_TOTAL
from rivus.core.contracts.portfolio import Portfolio
from rivus.core.market_data.bars.bar_builder import Bar, Frequency
from rivus.core.market_data.catalog.field_definition import FieldDefinition
from rivus.core.market_data.fields.constant import UNBOUNDED_CARRY
from rivus.core.market_data.fields.coverage_log import FieldCoverageReason
from rivus.core.market_data.fields.data_context import DataContext
from rivus.core.market_data.fields.errors import UnknownFieldError
from rivus.core.market_data.fields.field.types import FieldCadence
from rivus.core.market_data.fields.types import AlignmentPolicy
from rivus.core.strategies.pipeline.trading_intent import TradingIntent
from rivus.core.trading.engine.attachments import EngineAttachments
from rivus.core.trading.engine.config import EngineConfig
from rivus.core.trading.engine.execution.adapter import SimulatedAdapter, SimulatedFillSettings
from rivus.core.trading.engine.run_spec import RunSpec
from rivus.core.trading.engine.trading_engine import TradingEngine

_NOW = datetime(2026, 6, 1, 12, 0, tzinfo=timezone.utc)
_INST = "polymarket_sports:nba-bos-bkn-2026-12-13"
_UNKNOWN_NAME = "nonexistent_field_typo_1532"


class _ProbeFieldStrategy:
    """Pipeline strategy that catches UnknownFieldError when reading a configured field."""

    def __init__(self, field_name: str) -> None:
        self._field_name = field_name
        self.caught_errors: list[UnknownFieldError] = []

    def target_intents(self, ctx: DataContext, portfolio: Portfolio) -> list[TradingIntent]:
        try:
            ctx.get_field(_INST, self._field_name, 1)
        except UnknownFieldError as exc:
            self.caught_errors.append(exc)
        return []


def _engine(
    strategy: _ProbeFieldStrategy,
    *,
    effective_fields: dict[str, FieldDefinition] | None = None,
) -> TradingEngine:
    return TradingEngine(
        strategy=strategy,
        execution_adapter=SimulatedAdapter(
            SimulatedFillSettings(fees_maker_bps=0.0, fees_taker_bps=0.0, slippage_bps=0.0)
        ),
        config=EngineConfig(
            initial_capital=Decimal("1000"),
            primary_frequency="1m",
            frequencies=["1m"],
        ),
        attachments=EngineAttachments(
            run_spec=RunSpec(effective_fields=effective_fields or {}),
        ),
    )


def _bar() -> Bar:
    return Bar(
        instrument_id=_INST,
        timestamp=_NOW,
        frequency=Frequency.M_1,
        open=0.5,
        high=0.5,
        low=0.5,
        close=0.5,
        volume=10.0,
        is_sealed=True,
    )


def _skip_entries(caplog: pytest.LogCaptureFixture) -> list[dict[str, object]]:
    records = [r for r in caplog.records if r.message == "strategy_field_coverage_skips"]
    assert len(records) == 1
    entries = records[0].__dict__["entries"]
    assert isinstance(entries, list)
    return entries


_TALLY_LOGGER = "rivus.core.trading.engine.strategy.field_coverage_tally"


def test_undeclared_catalog_field_logs_undeclared_field_with_required_fields_hint(
    caplog: pytest.LogCaptureFixture,
) -> None:
    strategy = _ProbeFieldStrategy(ESPN_ODDS_OPEN_TOTAL)
    engine = _engine(strategy)

    with caplog.at_level(logging.WARNING, logger=_TALLY_LOGGER):
        engine.process_step([_bar()])
        engine.stop()

    assert len(strategy.caught_errors) == 1
    msg = str(strategy.caught_errors[0])
    assert ESPN_ODDS_OPEN_TOTAL in msg
    assert "required_fields()" in msg
    assert "field catalog" in msg

    entries = _skip_entries(caplog)
    assert len(entries) == 1
    assert entries[0]["field_name"] == ESPN_ODDS_OPEN_TOTAL
    assert entries[0]["reason"] == FieldCoverageReason.UNDECLARED_FIELD.value


def test_nonexistent_field_still_logs_unknown_field(
    caplog: pytest.LogCaptureFixture,
) -> None:
    strategy = _ProbeFieldStrategy(_UNKNOWN_NAME)
    engine = _engine(strategy)

    with caplog.at_level(logging.WARNING, logger=_TALLY_LOGGER):
        engine.process_step([_bar()])
        engine.stop()

    assert len(strategy.caught_errors) == 1
    msg = str(strategy.caught_errors[0])
    assert _UNKNOWN_NAME in msg
    assert msg.startswith("Unknown field ")

    entries = _skip_entries(caplog)
    assert len(entries) == 1
    assert entries[0]["field_name"] == _UNKNOWN_NAME
    assert entries[0]["reason"] == FieldCoverageReason.UNKNOWN_FIELD.value


def test_declared_catalog_field_is_not_refused_as_undeclared(
    caplog: pytest.LogCaptureFixture,
) -> None:
    strategy = _ProbeFieldStrategy(ESPN_ODDS_OPEN_TOTAL)
    definition = FieldDefinition(
        name=ESPN_ODDS_OPEN_TOTAL,
        cadence=FieldCadence.EVENT,
        alignment_policy=AlignmentPolicy.FFILL,
        carry=UNBOUNDED_CARRY,
        description="test definition",
    )
    engine = _engine(strategy, effective_fields={ESPN_ODDS_OPEN_TOTAL: definition})

    ctx = engine._build_data_context(_NOW)
    assert ctx._declared_field_names is not None
    assert ESPN_ODDS_OPEN_TOTAL in ctx._declared_field_names
    assert ctx._known_catalog_field_names is not None
    assert ESPN_ODDS_OPEN_TOTAL in ctx._known_catalog_field_names
