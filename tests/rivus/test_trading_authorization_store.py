"""The owner's trading authorization: revocation keeps the engine bootable and refuses new risk;
every write that depends on a read is conditional."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from decimal import Decimal

import pytest

from rivus.adapters.local.brokers.trading_authorization import (
    TradingAuthorizationConflictError,
    TradingAuthorizationRefusal,
    TradingAuthorizationStore,
    TradingCaps,
)
from rivus.adapters.local.brokers.trading_authorization_gate import require_trading_authorization
from rivus.core.trading.brokers.errors import TradingNotAuthorizedError
from tests.support.trading_record_rows import TradingRecordRows

_USER = "alice"
_VENUE = "alpaca"
_AT = "2026-12-13T00:00:00+00:00"
_CAPS = TradingCaps(max_order_notional=Decimal("100"), max_position_notional=Decimal("500"))


def _enable(store: TradingAuthorizationStore) -> None:
    store.record(_USER, _VENUE, consent_version="v1", authorized_at=_AT, caps=_CAPS)


def _new_risk(store: TradingAuthorizationStore) -> TradingAuthorizationRefusal | None:
    return store.evaluate_order(
        _USER,
        _VENUE,
        order_notional=Decimal("10"),
        current_position_notional=Decimal("0"),
        increases_position=True,
    )


def test_a_revoked_owner_still_boots_and_is_refused_new_risk_but_not_exits() -> None:
    store = TradingAuthorizationStore(lambda _user: TradingRecordRows())
    with pytest.raises(TradingNotAuthorizedError):
        require_trading_authorization(_USER, _VENUE, store)

    rows = TradingRecordRows()
    store = TradingAuthorizationStore(lambda _user: rows)
    _enable(store)
    store.revoke(_USER, _VENUE, revoked_at="2026-12-14T00:00:00+00:00")

    require_trading_authorization(_USER, _VENUE, store)
    assert _new_risk(store) is TradingAuthorizationRefusal.NOT_AUTHORIZED
    exit_verdict = store.evaluate_order(
        _USER,
        _VENUE,
        order_notional=Decimal("10"),
        current_position_notional=Decimal("10"),
        increases_position=False,
    )
    assert exit_verdict is None
    with pytest.raises(TradingNotAuthorizedError):
        store.set_paused(_USER, _VENUE, False)


def test_enabling_again_after_a_revoke_stands_and_a_second_enable_is_refused() -> None:
    rows = TradingRecordRows()
    store = TradingAuthorizationStore(lambda _user: rows)
    _enable(store)
    with pytest.raises(TradingAuthorizationConflictError):
        _enable(store)
    store.revoke(_USER, _VENUE, revoked_at="2026-12-14T00:00:00+00:00")

    _enable(store)

    record = store.require(_USER, _VENUE)
    assert record.active and record.caps == _CAPS
    assert _new_risk(store) is None


class _RacedRows(TradingRecordRows):
    """Shares ``rows`` with a plain backend; runs ``rival`` once, right before its first
    conditional write, as a concurrent request would land between the read and the write."""

    def __init__(self, shared: TradingRecordRows, rival: Callable[[], None]) -> None:
        super().__init__()
        self.rows = shared.rows
        self._rival: list[Callable[[], None]] = [rival]

    def _race(self) -> None:
        while self._rival:
            self._rival.pop()()

    def write_if_absent_with_attrs(
        self, key: str, data: object, extra_attrs: Mapping[str, str | int]
    ) -> bool:
        self._race()
        return super().write_if_absent_with_attrs(key, data, extra_attrs)

    def conditional_replace_json(
        self,
        key: str,
        data: Mapping[str, object],
        extra_attrs: dict[str, str],
        expected_fields: Mapping[str, object],
    ) -> bool:
        self._race()
        return super().conditional_replace_json(key, data, extra_attrs, expected_fields)


def test_a_concurrent_enable_cannot_silently_overwrite_the_first() -> None:
    shared = TradingRecordRows()
    rival_store = TradingAuthorizationStore(lambda _user: shared)
    rival_caps = TradingCaps(max_order_notional=Decimal("1"), max_position_notional=Decimal("2"))

    def rival_enables() -> None:
        rival_store.record(_USER, _VENUE, consent_version="v1", authorized_at=_AT, caps=rival_caps)

    raced = TradingAuthorizationStore(lambda _user: _RacedRows(shared, rival_enables))
    with pytest.raises(TradingAuthorizationConflictError):
        _enable(raced)

    assert rival_store.require(_USER, _VENUE).caps == rival_caps


def test_a_resume_racing_a_revoke_cannot_undo_the_revoke() -> None:
    shared = TradingRecordRows()
    plain = TradingAuthorizationStore(lambda _user: shared)
    _enable(plain)
    plain.set_paused(_USER, _VENUE, True)

    def rival_revokes() -> None:
        plain.revoke(_USER, _VENUE, revoked_at="2026-12-14T00:00:00+00:00")

    raced = TradingAuthorizationStore(lambda _user: _RacedRows(shared, rival_revokes))
    with pytest.raises(TradingAuthorizationConflictError):
        raced.set_paused(_USER, _VENUE, False)

    assert not plain.require(_USER, _VENUE).active
    assert _new_risk(plain) is TradingAuthorizationRefusal.NOT_AUTHORIZED


def test_a_row_written_before_revocation_was_kept_reads_as_standing() -> None:
    rows = TradingRecordRows()
    rows.write(
        "trading-authorization/alpaca",
        {
            "venue": _VENUE,
            "consent_version": "v1",
            "authorized_at": _AT,
            "paused": False,
            "caps": {"max_order_notional": "100", "max_position_notional": "500"},
        },
    )
    store = TradingAuthorizationStore(lambda _user: rows)

    assert store.require(_USER, _VENUE).active
    store.revoke(_USER, _VENUE, revoked_at="2026-12-14T00:00:00+00:00")
    assert _new_risk(store) is TradingAuthorizationRefusal.NOT_AUTHORIZED
