"""Generic unit tests for AShareExecutionPolicy session-context and price-scale hooks."""

from __future__ import annotations

from datetime import date, datetime, timezone
from decimal import Decimal

import pytest

from rivus.core.contracts.portfolio import Portfolio, Position
from rivus.core.contracts.signal import SignalOrderType
from rivus.core.trading.execution.a_share_policy import (
    AShareExecutionPolicy,
    AShareLimitLock,
    AShareOrderIntent,
    AShareRejectReason,
    AShareSessionContext,
    clear_a_share_session_context_resolvers,
    market_fill_lock,
    price_band_for,
    recover_raw_price,
    register_a_share_session_context_resolver,
    round_engine_sized_quantity,
    unregister_a_share_session_context_resolver,
)

_D = Decimal
_MAINBOARD = "600519.SH"
_CHINEXT = "300750.SZ"
_STAR = "688981.SH"
_DAY = datetime(2024, 1, 15, 2, 0, tzinfo=timezone.utc)


def _portfolio(instrument_id: str, qty: str) -> Portfolio:
    positions = {}
    if _D(qty) != 0:
        positions[instrument_id] = Position(
            instrument_id=instrument_id,
            quantity=_D(qty),
            entry_price=_D("100"),
            current_price=_D("100"),
        )
    return Portfolio(timestamp=_DAY, cash=_D("1000000"), positions=positions)


def test_price_band_for_covers_st_chinext_reform_and_star() -> None:
    assert price_band_for(_MAINBOARD, session_date=date(2024, 1, 15), is_st=False) == _D("0.10")
    assert price_band_for(_MAINBOARD, session_date=date(2024, 1, 15), is_st=True) == _D("0.05")
    assert price_band_for(_CHINEXT, session_date=date(2020, 8, 21), is_st=False) == _D("0.10")
    assert price_band_for(_CHINEXT, session_date=date(2020, 8, 21), is_st=True) == _D("0.05")
    assert price_band_for(_CHINEXT, session_date=date(2020, 8, 24), is_st=False) == _D("0.20")
    assert price_band_for(_CHINEXT, session_date=date(2020, 8, 24), is_st=True) == _D("0.20")
    assert price_band_for(_STAR, session_date=date(2024, 1, 15), is_st=True) == _D("0.20")


def test_recover_raw_price_and_fail_closed_invalid_scale() -> None:
    assert recover_raw_price(_D("120.00"), _D("4.0")) == _D("30.00")
    for bad in (None, _D("0"), _D("-1"), _D("NaN"), _D("Infinity")):
        with pytest.raises(ValueError):
            recover_raw_price(_D("100"), bad)


def test_scaled_lot_sizing_and_fail_closed_missing_scale() -> None:
    ctx = AShareSessionContext(price_scale_factor=_D("8"), require_price_scale_factor=True)
    # 25 scaled units * 8 = 200 raw shares -> 2 lots -> 25 scaled units
    assert round_engine_sized_quantity(_D("25"), _MAINBOARD, session_context=ctx) == _D("25")
    # 18.75 scaled units * 8 = 150 raw shares -> rounds down to 100 raw shares -> 12.5 scaled units
    assert round_engine_sized_quantity(_D("18.75"), _MAINBOARD, session_context=ctx) == _D("12.5")
    # Below 1 raw lot (80 raw shares = 10 scaled units) -> 0
    assert round_engine_sized_quantity(_D("10"), _MAINBOARD, session_context=ctx) == _D("0")
    # STAR >= 200 raw shares, 1-share increments: 205 / 5 = 41 scaled units
    star_ctx = AShareSessionContext(price_scale_factor=_D("5"), require_price_scale_factor=True)
    assert round_engine_sized_quantity(_D("41"), _STAR, session_context=star_ctx) == _D("41")
    # Missing required scale factor fails closed to 0
    missing_ctx = AShareSessionContext(price_scale_factor=None, require_price_scale_factor=True)
    assert round_engine_sized_quantity(_D("100"), _MAINBOARD, session_context=missing_ctx) == _D(
        "0"
    )


def test_market_fill_lock_exchange_limits_halts_ipo_and_missing_scale() -> None:
    # Scaled prices (factor=4): raw up_limit=10.50 (ST 5%), raw down_limit=9.50
    st_ctx = AShareSessionContext(
        up_limit=_D("10.50"),
        down_limit=_D("9.50"),
        is_st=True,
        price_scale_factor=_D("4"),
        require_price_scale_factor=True,
    )
    # Scaled open 42.00 -> raw 10.50 -> limit-up buy blocked
    assert (
        market_fill_lock(_MAINBOARD, _D("25"), _D("42.00"), _D("40.00"), session_context=st_ctx)
        is AShareLimitLock.LIMIT_UP_BUY
    )
    # Scaled open 38.00 -> raw 9.50 -> limit-down sell blocked
    assert (
        market_fill_lock(_MAINBOARD, _D("-25"), _D("38.00"), _D("40.00"), session_context=st_ctx)
        is AShareLimitLock.LIMIT_DOWN_SELL
    )
    # Scaled open 40.40 -> raw 10.10 -> allowed
    assert (
        market_fill_lock(_MAINBOARD, _D("25"), _D("40.40"), _D("40.00"), session_context=st_ctx)
        is None
    )

    # Suspended and intraday halt block both buy and sell
    susp_ctx = AShareSessionContext(is_suspended=True)
    assert (
        market_fill_lock(_MAINBOARD, _D("100"), _D("10.00"), None, session_context=susp_ctx)
        is AShareLimitLock.SUSPENDED
    )
    halt_ctx = AShareSessionContext(is_intraday_halt=True)
    assert (
        market_fill_lock(_MAINBOARD, _D("-100"), _D("10.00"), None, session_context=halt_ctx)
        is AShareLimitLock.INTRADAY_HALT
    )

    # IPO no-limit allows arbitrary price move
    ipo_ctx = AShareSessionContext(
        is_ipo_no_limit=True,
        price_scale_factor=_D("2"),
        require_price_scale_factor=True,
    )
    assert (
        market_fill_lock(_STAR, _D("100"), _D("500.00"), _D("20.00"), session_context=ipo_ctx)
        is None
    )

    # Missing required scale factor fails closed
    missing_ctx = AShareSessionContext(price_scale_factor=None, require_price_scale_factor=True)
    assert (
        market_fill_lock(
            _MAINBOARD, _D("100"), _D("10.00"), _D("10.00"), session_context=missing_ctx
        )
        is AShareLimitLock.MISSING_PRICE_SCALE
    )


def test_policy_check_uses_registered_context_resolver_and_fails_closed() -> None:
    def _resolver(
        instrument_id: str, _now: datetime, _field_store: object | None
    ) -> AShareSessionContext | None:
        if instrument_id == _MAINBOARD:
            return AShareSessionContext(
                up_limit=_D("10.50"),
                down_limit=_D("9.50"),
                is_st=True,
                price_scale_factor=_D("4"),
                require_price_scale_factor=True,
            )
        return None

    register_a_share_session_context_resolver(_resolver)
    try:
        policy = AShareExecutionPolicy()
        # 25 scaled units * 4 = 100 raw shares (valid 1 lot); limit 42.00 / 4 = 10.50 (inside ST)
        ok = policy.check(
            AShareOrderIntent(_MAINBOARD, _D("25"), SignalOrderType.LIMIT, _D("42.00")),
            _portfolio(_MAINBOARD, "0"),
            _D("40.00"),
            _DAY,
        )
        assert ok.allowed is True

        # Limit 42.08 / 4 = 10.52 > 10.50 + 0.004 -> rejected by ST 5% limit
        bad_limit = policy.check(
            AShareOrderIntent(_MAINBOARD, _D("25"), SignalOrderType.LIMIT, _D("42.08")),
            _portfolio(_MAINBOARD, "0"),
            _D("40.00"),
            _DAY,
        )
        assert bad_limit.allowed is False
        assert bad_limit.reason is AShareRejectReason.PRICE_BAND

        # Missing required scale factor fails closed in check()
        missing = policy.check(
            AShareOrderIntent(_MAINBOARD, _D("25"), SignalOrderType.MARKET),
            _portfolio(_MAINBOARD, "0"),
            _D("40.00"),
            _DAY,
            session_context=AShareSessionContext(
                price_scale_factor=None, require_price_scale_factor=True
            ),
        )
        assert missing.allowed is False
        assert missing.reason is AShareRejectReason.MISSING_PRICE_SCALE
    finally:
        unregister_a_share_session_context_resolver(_resolver)
        clear_a_share_session_context_resolvers()


def test_session_context_validation_pre_reform_date_and_no_overshoot_rounding() -> None:
    with pytest.raises(ValueError):
        AShareSessionContext(up_limit=_D("11.00"), down_limit=None)
    with pytest.raises(ValueError):
        AShareSessionContext(up_limit=None, down_limit=_D("9.00"))
    with pytest.raises(ValueError):
        AShareSessionContext(limit_tick_tolerance=_D("-0.01"))
    with pytest.raises(ValueError):
        AShareSessionContext(limit_tick_tolerance=_D("NaN"))

    pre_reform_now = datetime(2020, 6, 1, 2, 0, tzinfo=timezone.utc)
    policy = AShareExecutionPolicy()
    assert (
        policy.check_market_fill(_CHINEXT, _D("100"), _D("11.50"), _D("10.00"), now=pre_reform_now)
        is AShareLimitLock.LIMIT_UP_BUY
    )
    bad_pre_limit = policy.check(
        AShareOrderIntent(_CHINEXT, _D("100"), SignalOrderType.LIMIT, _D("11.50")),
        _portfolio(_CHINEXT, "0"),
        _D("10.00"),
        pre_reform_now,
        session_context=AShareSessionContext(),
    )
    assert bad_pre_limit.allowed is False
    assert bad_pre_limit.reason is AShareRejectReason.PRICE_BAND

    ctx_4 = AShareSessionContext(price_scale_factor=_D("4"), require_price_scale_factor=True)
    assert round_engine_sized_quantity(_D("24.9999999"), _MAINBOARD, session_context=ctx_4) == _D(
        "0"
    )
    assert round_engine_sized_quantity(_D("-24.9999999"), _MAINBOARD, session_context=ctx_4) == _D(
        "-24.75"
    )
    ctx_3 = AShareSessionContext(price_scale_factor=_D("3"), require_price_scale_factor=True)
    exact_third = _D("100") / _D("3")
    assert (
        round_engine_sized_quantity(exact_third, _MAINBOARD, session_context=ctx_3) == exact_third
    )

    with pytest.raises(ValueError):
        market_fill_lock(_MAINBOARD, _D("25"), _D("NaN"), _D("40.00"), session_context=ctx_4)
    assert (
        policy.session_block_reason(
            _MAINBOARD, session_context=AShareSessionContext(is_suspended=True)
        )
        is AShareRejectReason.SUSPENDED
    )
    assert (
        policy.session_block_reason(
            _MAINBOARD,
            session_context=AShareSessionContext(
                price_scale_factor=None, require_price_scale_factor=True
            ),
        )
        is AShareRejectReason.MISSING_PRICE_SCALE
    )
