"""Regression tests for per-field scoped health checks and RunSpec scope validation."""

from __future__ import annotations

import copy
import dataclasses
import logging
import pickle
from datetime import date, datetime, timezone
from decimal import Decimal
from pathlib import Path
from types import MappingProxyType
from typing import cast

import pytest

from rivus.adapters.macro.constant import MACRO_ACTUAL, MACRO_CPI_INSTRUMENT
from rivus.adapters.macro.source import SOURCE as MACRO_SOURCE
from rivus.adapters.sec.constant import XBRL_ROE, XBRL_SALES_PS
from rivus.adapters.sec.xbrl_source import xbrl_field_definitions
from rivus.core.contracts.portfolio import Portfolio
from rivus.core.market_data.catalog.field_definition import FieldDefinition
from rivus.core.market_data.fields.constant import (
    FIELDS_DIRNAME,
    RIVUS_DATABASE_DIRNAME,
    UNBOUNDED_CARRY,
)
from rivus.core.market_data.fields.data_context import DataContext
from rivus.core.market_data.fields.field.store import FieldStore, FieldStoreLocation
from rivus.core.market_data.fields.field.types import FieldCadence, FieldObservation
from rivus.core.market_data.fields.ingestion.field.writer import write_field_series
from rivus.core.market_data.fields.types import AlignmentPolicy
from rivus.core.strategies.pipeline.trading_intent import TradingIntent
from rivus.core.trading.engine.attachments import EngineAttachments
from rivus.core.trading.engine.config import EngineConfig
from rivus.core.trading.engine.execution.adapter import SimulatedAdapter, SimulatedFillSettings
from rivus.core.trading.engine.field import health_check as health_check_mod
from rivus.core.trading.engine.field.health_check import FieldHealthScope, check_field_health
from rivus.core.trading.engine.run_spec import (
    NO_RUN_SPEC,
    RunSpec,
    freeze_field_health_scopes,
)
from rivus.core.trading.engine.trading_engine import TradingEngine

_UTC = timezone.utc
_XBRL_DEFS = {d.name: d for d in xbrl_field_definitions() if d.name in (XBRL_ROE, XBRL_SALES_PS)}
_CRYPTO_FIELD = FieldDefinition(
    name="perp_basis_daily",
    cadence=FieldCadence.DAILY,
    alignment_policy=AlignmentPolicy.FFILL,
    carry=UNBOUNDED_CARRY,
    description="synthetic daily perpetual basis field for scoping tests",
)
_MACRO_ACTUAL_DEF = next(d for d in MACRO_SOURCE.field_definitions if d.name == MACRO_ACTUAL)

_ScopePairs = tuple[tuple[str, tuple[str, ...]], ...]


class _NoopStrategy:
    def target_intents(self, ctx: DataContext, portfolio: Portfolio) -> list[TradingIntent]:
        del ctx, portfolio
        return []


def _make_store(tmp_path: Path, definitions: dict[str, FieldDefinition]) -> FieldStore:
    return FieldStore(definitions, location=FieldStoreLocation(root=tmp_path / "fields"))


def test_mixed_market_scoped_equity_field_no_false_alert_and_alerts_when_stale(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Equity fields scoped to us_equity:* ignore okx_perp:* and still alert when stale."""
    today = date(2026, 12, 29)
    fresh_obs = datetime(2026, 11, 15, 20, 0, tzinfo=_UTC)
    stale_obs = datetime(2026, 6, 1, 20, 0, tzinfo=_UTC)

    declared = {XBRL_ROE: _XBRL_DEFS[XBRL_ROE]}
    store = _make_store(tmp_path, declared)
    store.append_many("AAPL", XBRL_ROE, [FieldObservation(fresh_obs, 0.28)])
    store.append_many("MSFT", XBRL_ROE, [FieldObservation(fresh_obs, 0.34)])

    all_instruments = ("okx_perp:BTC-USDT", "us_equity:AAPL", "us_equity:MSFT")
    equity_scope = FieldHealthScope.from_mapping(
        all_instruments, {XBRL_ROE: ("us_equity:AAPL", "us_equity:MSFT")}
    )

    # Without scoping, okx_perp:BTC-USDT has no XBRL parquet and alerts.
    unscoped = check_field_health(store, declared, all_instruments, today)
    assert unscoped is not None
    assert f"{XBRL_ROE}/okx_perp:BTC-USDT missing" in unscoped.summary

    # With per-field scoping, equity refs are monitored without false-alerting on okx_perp:*.
    with caplog.at_level(logging.ERROR):
        caplog.clear()
        assert check_field_health(store, declared, equity_scope, today) is None
        assert not [r for r in caplog.records if r.message == "engine_declared_fields_not_fresh"]

    # Also works when fallback instruments is empty (e.g., schedule-driven universe + equity refs).
    empty_fallback_scope = FieldHealthScope.from_mapping(
        (), {XBRL_ROE: ("us_equity:AAPL", "us_equity:MSFT")}
    )
    assert check_field_health(store, declared, empty_fallback_scope, today) is None

    # Staleness on a scoped us_equity:* instrument still alerts loudly.
    store.replace_series("MSFT", XBRL_ROE, [FieldObservation(stale_obs, 0.30)])
    with caplog.at_level(logging.ERROR):
        caplog.clear()
        stale_health = check_field_health(store, declared, equity_scope, today)
        assert stale_health is not None
        assert f"{XBRL_ROE}/us_equity:MSFT stale" in stale_health.summary
        assert "okx_perp:BTC-USDT" not in stale_health.summary
        assert any(r.message == "engine_declared_fields_not_fresh" for r in caplog.records)


def test_mixed_market_distinct_crypto_equity_and_broadcast_scopes(tmp_path: Path) -> None:
    """Crypto, equity, and broadcast fields each check strictly against their own scope."""
    today = date(2026, 12, 29)
    fresh_daily = datetime(2026, 12, 28, 20, 0, tzinfo=_UTC)
    fresh_quarterly = datetime(2026, 11, 15, 20, 0, tzinfo=_UTC)
    stale_daily = datetime(2026, 12, 1, 20, 0, tzinfo=_UTC)

    declared = {
        _CRYPTO_FIELD.name: _CRYPTO_FIELD,
        XBRL_ROE: _XBRL_DEFS[XBRL_ROE],
        MACRO_ACTUAL: _MACRO_ACTUAL_DEF,
    }
    store = _make_store(tmp_path, declared)
    store.append_many(
        "okx_perp:BTC-USDT",
        _CRYPTO_FIELD.name,
        [FieldObservation(fresh_daily, 0.01)],
    )
    store.append_many("AAPL", XBRL_ROE, [FieldObservation(fresh_quarterly, 0.25)])
    write_field_series(
        store,
        MACRO_CPI_INSTRUMENT,
        MACRO_ACTUAL,
        [FieldObservation(datetime(2026, 12, 15, 13, 30, tzinfo=_UTC), 2.8)],
    )

    scope = FieldHealthScope.from_mapping(
        ("okx_perp:BTC-USDT", "us_equity:AAPL"),
        {
            _CRYPTO_FIELD.name: ("okx_perp:BTC-USDT",),
            XBRL_ROE: ("us_equity:AAPL",),
        },
    )
    assert check_field_health(store, declared, scope, today) is None

    store.replace_series(
        "okx_perp:BTC-USDT", _CRYPTO_FIELD.name, [FieldObservation(stale_daily, 0.02)]
    )
    health = check_field_health(store, declared, scope, today)
    assert health is not None
    assert f"{_CRYPTO_FIELD.name}/okx_perp:BTC-USDT stale" in health.summary
    assert "AAPL" not in health.summary


def test_default_none_preserves_legacy_cartesian_single_market_behavior(tmp_path: Path) -> None:
    """Plain tuple or FieldHealthScope(..., None) preserves full-Cartesian checks verbatim."""
    today = date(2026, 12, 29)
    fresh_obs = datetime(2026, 11, 15, 20, 0, tzinfo=_UTC)
    declared = {XBRL_ROE: _XBRL_DEFS[XBRL_ROE], XBRL_SALES_PS: _XBRL_DEFS[XBRL_SALES_PS]}
    store = _make_store(tmp_path, declared)

    for symbol in ("AAPL", "MSFT"):
        store.append_many(symbol, XBRL_ROE, [FieldObservation(fresh_obs, 0.2)])
    store.append_many("AAPL", XBRL_SALES_PS, [FieldObservation(fresh_obs, 12.0)])

    instruments = ("us_equity:AAPL", "us_equity:MSFT")
    missing_health = check_field_health(store, declared, instruments, today)
    assert missing_health is not None
    assert "1 of 4 field cells not fresh" in missing_health.summary
    assert f"{XBRL_SALES_PS}/us_equity:MSFT missing" in missing_health.summary
    assert (
        check_field_health(store, declared, FieldHealthScope(instruments, None), today)
        == missing_health
    )

    store.append_many("MSFT", XBRL_SALES_PS, [FieldObservation(fresh_obs, 15.0)])
    assert check_field_health(store, declared, instruments, today) is None

    # Legacy empty instruments with no broadcast fields remains None when unscoped.
    assert check_field_health(store, declared, (), today) is None


def test_empty_missing_and_typo_scope_edge_cases_alert_without_false_green_silence(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Empty scopes, omitted fallback empties, bare strings, and typo keys fail loudly."""
    today = date(2026, 12, 29)
    fresh_obs = datetime(2026, 11, 15, 20, 0, tzinfo=_UTC)
    declared = {XBRL_ROE: _XBRL_DEFS[XBRL_ROE], XBRL_SALES_PS: _XBRL_DEFS[XBRL_SALES_PS]}
    store = _make_store(tmp_path, declared)
    store.append_many("AAPL", XBRL_ROE, [FieldObservation(fresh_obs, 0.2)])
    store.append_many("AAPL", XBRL_SALES_PS, [FieldObservation(fresh_obs, 12.0)])

    # 1. Explicit empty scope for one declared field alongside a healthy sibling still alerts.
    with caplog.at_level(logging.ERROR):
        caplog.clear()
        empty_one = check_field_health(
            store,
            declared,
            FieldHealthScope.from_mapping(
                ("us_equity:AAPL",),
                {XBRL_ROE: (), XBRL_SALES_PS: ("us_equity:AAPL",)},
            ),
            today,
        )
        assert empty_one is not None
        assert XBRL_ROE in empty_one.summary
        assert any(r.message == "engine_declared_fields_not_fresh" for r in caplog.records)

    # 2. Explicit empty scope for the only declared field alerts (no false-green None).
    empty_only = check_field_health(
        store,
        {XBRL_ROE: _XBRL_DEFS[XBRL_ROE]},
        FieldHealthScope.from_mapping(("us_equity:AAPL",), {XBRL_ROE: ()}),
        today,
    )
    assert empty_only is not None
    assert XBRL_ROE in empty_only.summary

    # 3. Missing key in instruments_by_field falls back to instruments (never silently dropped).
    missing_key_fallback = check_field_health(
        store,
        declared,
        FieldHealthScope.from_mapping(
            ("okx_perp:BTC-USDT", "us_equity:AAPL"),
            {XBRL_ROE: ("us_equity:AAPL",)},
        ),
        today,
    )
    assert missing_key_fallback is not None
    assert f"{XBRL_SALES_PS}/okx_perp:BTC-USDT missing" in missing_key_fallback.summary

    # 4. Missing key in instruments_by_field with empty fallback instruments alerts cleanly.
    missing_key_empty_fallback = check_field_health(
        store,
        declared,
        FieldHealthScope.from_mapping((), {XBRL_ROE: ("us_equity:AAPL",)}),
        today,
    )
    assert missing_key_empty_fallback is not None
    assert XBRL_SALES_PS in missing_key_empty_fallback.summary

    # 5. Empty instruments_by_field mapping with empty fallback instruments alerts cleanly.
    empty_both = check_field_health(
        store,
        {XBRL_ROE: _XBRL_DEFS[XBRL_ROE]},
        FieldHealthScope.from_mapping((), {}),
        today,
    )
    assert empty_both is not None
    assert XBRL_ROE in empty_both.summary

    # 6. Unknown/typo key in instruments_by_field alerts loudly even when all declared cells fresh.
    with caplog.at_level(logging.ERROR):
        caplog.clear()
        typo_health = check_field_health(
            store,
            {XBRL_ROE: _XBRL_DEFS[XBRL_ROE]},
            FieldHealthScope.from_mapping(("us_equity:AAPL",), {"xbrl_roee": ("us_equity:AAPL",)}),
            today,
        )
        assert typo_health is not None
        assert "unknown field health scope key(s): xbrl_roee" in typo_health.summary
        assert any(r.message == "engine_declared_fields_not_fresh" for r in caplog.records)

    # 7. Bare strings are rejected immediately rather than iterating character-by-character.
    with pytest.raises(TypeError):
        check_field_health(store, declared, cast(tuple[str, ...], "us_equity:AAPL"), today)
    with pytest.raises(TypeError):
        FieldHealthScope.from_mapping(
            ("us_equity:AAPL",),
            cast(dict[str, tuple[str, ...]], {XBRL_ROE: "us_equity:AAPL"}),
        )
    with pytest.raises(TypeError):
        FieldHealthScope(
            instruments=("us_equity:AAPL",),
            instruments_by_field=cast(_ScopePairs, ((XBRL_ROE, "us_equity:AAPL"),)),
        )
    with pytest.raises(ValueError):
        FieldHealthScope(
            instruments=("us_equity:AAPL",),
            instruments_by_field=(
                (XBRL_ROE, ("us_equity:AAPL",)),
                (XBRL_ROE, ("us_equity:MSFT",)),
            ),
        )


def test_read_failure_still_reports_concurrent_unscoped_and_unknown_fields(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A store read failure does not mask concurrent empty-scope or typo-key alerts."""
    today = date(2026, 12, 29)
    declared = {XBRL_ROE: _XBRL_DEFS[XBRL_ROE], XBRL_SALES_PS: _XBRL_DEFS[XBRL_SALES_PS]}
    store = _make_store(tmp_path, declared)

    def _boom(_store: FieldStore, _instrument: str, _field: str) -> datetime | None:
        raise OSError("disk read failed")

    monkeypatch.setattr(health_check_mod, "latest_observation_timestamp", _boom)
    scope = FieldHealthScope.from_mapping(
        ("us_equity:AAPL",),
        {
            XBRL_ROE: ("us_equity:AAPL",),
            XBRL_SALES_PS: (),
            "xbrl_typo": ("us_equity:AAPL",),
        },
    )
    with caplog.at_level(logging.ERROR):
        caplog.clear()
        health = check_field_health(store, declared, scope, today)
        assert health is not None
        assert "field health check failed: OSError" in health.summary
        assert f"empty field health scope for: {XBRL_SALES_PS}" in health.summary
        assert "unknown field health scope key(s): xbrl_typo" in health.summary
        assert any(r.message == "engine_declared_fields_not_fresh" for r in caplog.records)


def test_run_spec_field_health_scopes_are_immutable_serializable_and_strictly_validated() -> None:
    """RunSpec detaches backing dicts, stays asdict/deepcopy/pickle-safe, and validates strictly."""
    assert NO_RUN_SPEC.field_health_instruments_by_field == ()
    assert dataclasses.fields(RunSpec)[-1].name == "field_health_instruments_by_field"

    # Empty MappingProxyType(backing) must detach so mutating backing cannot mutate RunSpec.
    empty_backing: dict[object, object] = {}
    empty_proxy = MappingProxyType(empty_backing)
    empty_spec = RunSpec(field_health_instruments_by_field=cast(_ScopePairs, empty_proxy))
    empty_backing["injected"] = ()
    empty_backing[123] = "not_a_tuple"
    assert empty_spec.field_health_instruments_by_field == ()

    # Non-empty MappingProxyType(backing) and plain dict must also detach cleanly.
    non_empty_backing: dict[str, tuple[str, ...]] = {
        XBRL_ROE: ("us_equity:AAPL", "us_equity:AAPL", "us_equity:MSFT")
    }
    non_empty_proxy = MappingProxyType(non_empty_backing)
    proxy_spec = RunSpec(field_health_instruments_by_field=cast(_ScopePairs, non_empty_proxy))
    non_empty_backing["injected"] = ()
    assert proxy_spec.field_health_instruments_by_field == (
        (XBRL_ROE, ("us_equity:AAPL", "us_equity:MSFT")),
    )

    caller_dict: dict[str, tuple[str, ...]] = {XBRL_ROE: ("us_equity:AAPL", "us_equity:MSFT")}
    dict_spec = RunSpec(
        field_health_instruments_by_field=freeze_field_health_scopes(caller_dict),
    )
    caller_dict["injected"] = ("okx_perp:BTC-USDT",)
    assert dict_spec.field_health_instruments_by_field == (
        (XBRL_ROE, ("us_equity:AAPL", "us_equity:MSFT")),
    )

    # RunSpec and FieldHealthScope both support asdict, deepcopy, and pickle round-trips.
    for spec_sample in (NO_RUN_SPEC, proxy_spec):
        as_dict = dataclasses.asdict(spec_sample)
        assert (
            as_dict["field_health_instruments_by_field"]
            == spec_sample.field_health_instruments_by_field
        )
        assert copy.deepcopy(spec_sample) == spec_sample
        assert pickle.loads(pickle.dumps(spec_sample)) == spec_sample

    scope_sample = FieldHealthScope(
        instruments=("okx_perp:BTC-USDT", "us_equity:AAPL"),
        instruments_by_field=((XBRL_ROE, ("us_equity:AAPL",)),),
    )
    assert dataclasses.asdict(scope_sample)["instruments_by_field"] == (
        (XBRL_ROE, ("us_equity:AAPL",)),
    )
    assert copy.deepcopy(scope_sample) == scope_sample
    assert pickle.loads(pickle.dumps(scope_sample)) == scope_sample

    bad_type_cases: list[object] = [
        [("xbrl_roe", ("us_equity:AAPL",))],
        ("not_a_pair",),
        (("xbrl_roe", ("us_equity:AAPL",), "extra"),),
        {123: ("us_equity:AAPL",)},
        {XBRL_ROE: ["us_equity:AAPL"]},
        {XBRL_ROE: {"us_equity:AAPL"}},
        {XBRL_ROE: "us_equity:AAPL"},
        {XBRL_ROE: (123,)},
        ((XBRL_ROE, "us_equity:AAPL"),),
    ]
    for bad in bad_type_cases:
        with pytest.raises(TypeError):
            RunSpec(field_health_instruments_by_field=cast(_ScopePairs, bad))

    bad_value_cases: list[object] = [
        {"": ("us_equity:AAPL",)},
        {" xbrl_roe": ("us_equity:AAPL",)},
        {XBRL_ROE: ()},
        {XBRL_ROE: ("",)},
        {XBRL_ROE: (" us_equity:AAPL ",)},
        ((XBRL_ROE, ("us_equity:AAPL",)), (XBRL_ROE, ("us_equity:MSFT",))),
    ]
    for bad_val in bad_value_cases:
        with pytest.raises(ValueError):
            RunSpec(field_health_instruments_by_field=cast(_ScopePairs, bad_val))


def test_trading_engine_threads_field_health_instruments_by_field(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """TradingEngine.verify_declared_fields applies RunSpec.field_health_instruments_by_field."""
    monkeypatch.setenv("RIVUS_DATA_ROOT", str(tmp_path))
    today = date(2026, 12, 29)
    fresh_obs = datetime(2026, 11, 15, 20, 0, tzinfo=_UTC)
    stale_obs = datetime(2026, 6, 1, 20, 0, tzinfo=_UTC)

    durable_root = tmp_path / RIVUS_DATABASE_DIRNAME / FIELDS_DIRNAME
    declared = {XBRL_ROE: _XBRL_DEFS[XBRL_ROE]}
    store = FieldStore(declared, location=FieldStoreLocation(root=durable_root))

    def _seed_roe(obs_ts: datetime, value: float) -> None:
        with monkeypatch.context() as mp:
            mp.setenv("RIVUS_DATA_ROOT", str(tmp_path / "writer_env"))
            store.replace_series("AAPL", XBRL_ROE, [FieldObservation(obs_ts, value)])

    _seed_roe(fresh_obs, 0.25)

    def _make_engine(run_spec: RunSpec) -> TradingEngine:
        return TradingEngine(
            strategy=_NoopStrategy(),
            execution_adapter=SimulatedAdapter(
                SimulatedFillSettings(fees_maker_bps=0.0, fees_taker_bps=0.0, slippage_bps=0.0)
            ),
            config=EngineConfig(
                initial_capital=Decimal("10000"),
                primary_frequency="1h",
                frequencies=["1h"],
            ),
            attachments=EngineAttachments(run_spec=run_spec),
        )

    scoped_engine = _make_engine(
        RunSpec(
            effective_fields=declared,
            inline_live_field_names=frozenset({"sg_live"}),
            field_health_instruments=("okx_perp:BTC-USDT", "us_equity:AAPL"),
            field_health_instruments_by_field=(
                (XBRL_ROE, ("us_equity:AAPL",)),
                ("sg_live", ("polymarket_sports:sample-game",)),
            ),
        )
    )
    try:
        assert scoped_engine.verify_declared_fields(today) is None
        _seed_roe(stale_obs, 0.20)
        stale_health = scoped_engine.verify_declared_fields(today)
        assert stale_health is not None
        assert f"{XBRL_ROE}/us_equity:AAPL stale" in stale_health.summary
        assert "okx_perp:BTC-USDT" not in stale_health.summary
        assert "BTC" not in stale_health.summary
    finally:
        scoped_engine.stop()

    _seed_roe(fresh_obs, 0.25)
    legacy_engine = _make_engine(
        RunSpec(
            effective_fields=declared,
            field_health_instruments=("okx_perp:BTC-USDT", "us_equity:AAPL"),
        )
    )
    try:
        legacy_health = legacy_engine.verify_declared_fields(today)
        assert legacy_health is not None
        assert f"{XBRL_ROE}/BTC missing" in legacy_health.summary
    finally:
        legacy_engine.stop()
