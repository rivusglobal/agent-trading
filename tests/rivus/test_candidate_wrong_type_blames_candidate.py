"""A candidate handing the platform a value of the wrong type is the author's error."""

from __future__ import annotations

from collections import Counter, OrderedDict, defaultdict, deque
from datetime import datetime, timezone
from decimal import Decimal
from itertools import chain
from types import MappingProxyType, SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest

from rivus.core.contracts.errors import CandidateContractTypeError, CandidateContractViolationError
from rivus.core.market_data.fields.data_context import DataContext
from rivus.core.market_data.warmup import resolve_warmup_bars_by_frequency
from rivus.core.strategies.capabilities import (
    strategy_required_fields,
    strategy_required_warmup_bars,
)
from rivus.core.strategies.pipeline.portfolio_constructor import (
    ScoreProportionalConstructor,
    TopNConstructor,
)
from rivus.core.strategies.pipeline.side import Side
from rivus.core.strategies.pipeline.trading_intent import TradingIntent
from rivus.core.trading.engine.trading_engine import TradingEngine

AT = datetime(2026, 1, 2, tzinfo=timezone.utc)


def test_a_float_weight_is_a_contract_type_error() -> None:
    with pytest.raises(CandidateContractTypeError, match="target_weight must be Decimal"):
        TradingIntent("AAA", Side.LONG, cast(Decimal, 0.2), reason="x")


def test_a_float_target_quantity_is_a_contract_type_error() -> None:
    with pytest.raises(CandidateContractTypeError, match="target_quantity must be Decimal"):
        TradingIntent(
            "AAA",
            Side.LONG,
            Decimal("0.2"),
            reason="x",
            target_quantity=cast(Decimal, 3.0),
        )


def test_a_float_max_gross_is_a_contract_type_error() -> None:
    with pytest.raises(CandidateContractTypeError, match="max_gross must be Decimal"):
        ScoreProportionalConstructor(cast(Decimal, 1.0))


def test_a_float_portfolio_limit_is_a_contract_type_error() -> None:
    with pytest.raises(CandidateContractTypeError, match="gross_exposure must be Decimal"):
        TopNConstructor(n_long=1, n_short=0, gross_exposure=cast(Decimal, 1.0))


def test_a_non_bool_include_pre_activation_is_a_contract_type_error() -> None:
    context = SimpleNamespace(_wallet_positions=object())
    with pytest.raises(CandidateContractTypeError, match="include_pre_activation must be a bool"):
        DataContext.get_wallet_positions(
            cast(DataContext, context),
            "0xa",
            include_pre_activation=cast(bool, 1),
        )


@pytest.mark.parametrize("returned", [None, "AAA", b"AAA", 5])
def test_target_intents_must_be_a_list_of_intents(returned: object) -> None:
    engine = SimpleNamespace(_exact_share_signal_ids=set())
    with pytest.raises(CandidateContractTypeError, match="must return a list of TradingIntent"):
        TradingEngine._intents_to_signals(cast(TradingEngine, engine), cast(Any, returned), AT)


def test_a_dict_among_the_intents_is_a_contract_type_error() -> None:
    engine = SimpleNamespace(_exact_share_signal_ids=set())
    with pytest.raises(CandidateContractTypeError, match="must return TradingIntent"):
        TradingEngine._intents_to_signals(cast(TradingEngine, engine), [{"AAA": 1}], AT)


class _Declares:
    def __init__(self, warmup: object, fields: object) -> None:
        self._warmup = warmup
        self._fields = fields

    def required_warmup_bars(self) -> object:
        return self._warmup

    def required_fields(self) -> object:
        return self._fields


@pytest.mark.parametrize("returned", [None, 5, ["1h"]])
def test_required_warmup_bars_must_be_a_mapping(returned: object) -> None:
    with pytest.raises(CandidateContractTypeError, match="required_warmup_bars must return"):
        strategy_required_warmup_bars(_Declares(returned, []))


@pytest.mark.parametrize("returned", [None, 5, "close", b"close"])
def test_required_fields_must_be_a_list(returned: object) -> None:
    with pytest.raises(CandidateContractTypeError, match="required_fields must return"):
        strategy_required_fields(_Declares({}, returned))


def test_the_type_error_is_also_a_value_error_and_a_type_error() -> None:
    assert issubclass(CandidateContractTypeError, CandidateContractViolationError)
    assert issubclass(CandidateContractTypeError, TypeError)


class _Warmup(dict[str, int]):
    pass


class _Fields(list[str]):
    pass


@pytest.mark.parametrize(
    "returned",
    [
        MappingProxyType({"1h": 5}),
        defaultdict(int, {"1h": 5}),
        OrderedDict({"1h": 5}),
        Counter({"1h": 5}),
        _Warmup({"1h": 5}),
    ],
)
def test_any_mapping_is_accepted_for_warmup(returned: object) -> None:
    assert strategy_required_warmup_bars(_Declares(returned, [])) == {"1h": 5}


@pytest.mark.parametrize(
    "returned",
    [
        {"close": 1}.keys(),
        (name for name in ["close"]),
        map(str, ["close"]),
        _Fields(["close"]),
        deque(["close"]),
        ("close",),
        {"close"},
    ],
)
def test_any_iterable_is_accepted_for_fields(returned: object) -> None:
    assert strategy_required_fields(_Declares({}, returned)) == ["close"]


def _weight_intent() -> TradingIntent:
    return TradingIntent("nyse:aaa", Side.LONG, Decimal("0.2"), reason="x")


@pytest.mark.parametrize(
    "build",
    [
        lambda i: {"k": i}.values(),
        lambda i: map(lambda x: x, [i]),
        lambda i: filter(None, [i]),
        lambda i: chain([i]),
        lambda i: deque([i]),
        lambda i: (x for x in [i]),
        lambda i: (i,),
    ],
)
def test_any_iterable_of_intents_is_accepted(build: object) -> None:
    engine = SimpleNamespace(_exact_share_signal_ids=set(), _strategy=SimpleNamespace())
    intent = _weight_intent()
    signals = TradingEngine._intents_to_signals(
        cast(TradingEngine, engine), cast(Any, build)(intent), AT
    )
    assert [s.instrument_id for s in signals] == ["nyse:aaa"]


@pytest.mark.parametrize("count", [None, "5", 2.5])
def test_a_non_integer_warmup_count_is_a_contract_type_error(count: object) -> None:
    with pytest.raises(CandidateContractTypeError, match="warmup bars"):
        resolve_warmup_bars_by_frequency(_Declares({"1h": count}, []), ["1h"], "s")


def test_a_numpy_integer_warmup_count_is_accepted() -> None:
    strategy = _Declares({"1h": np.int64(5)}, [])
    assert resolve_warmup_bars_by_frequency(strategy, ["1h"], "s") == {"1h": 5}
