"""The removed user-code surface: what the one detector reports, and what an engine refuses."""

from __future__ import annotations

import pytest

import rivus_sdk
from rivus.core.market_data.fields.data_context import DataContext
from rivus.core.prediction_markets.contracts.prediction_contract_spec import PredictionContractSpec
from rivus.core.strategies.pipeline.trading_intent import TradingIntent
from rivus.core.strategies.validation.removed_surface import (
    DATA_CONTEXT_REPLACEMENTS,
    STRATEGY_HOOK_REPLACEMENTS,
    RemovedStrategyHookError,
    Surface,
    refuse_removed_hooks,
    refused_uses,
    removed_surface_error,
    removed_surface_uses,
)
from rivus.core.trading.engine.trading_engine import TradingEngine


def _found(source: str) -> list[tuple[Surface, str]]:
    return [(use.surface, use.name) for use in refused_uses(source)]


def test_the_listed_surface_is_really_gone_from_the_framework() -> None:
    assert not DATA_CONTEXT_REPLACEMENTS.keys() & set(dir(DataContext))
    assert "polymarket_url" not in PredictionContractSpec.__dataclass_fields__
    assert "weight_basis" not in TradingIntent.__dataclass_fields__
    assert not hasattr(rivus_sdk, "WeightBasis")


@pytest.mark.parametrize("name", sorted(DATA_CONTEXT_REPLACEMENTS))
@pytest.mark.parametrize(
    "line",
    [
        "ctx.{name}('f')",
        "self.ctx.{name}('f')",
        "bound = ctx.{name}",
        "getattr(ctx, '{name}', None)",
        "hasattr(ctx, '{name}')",
    ],
)
def test_every_spelling_of_a_removed_context_method_is_found(name: str, line: str) -> None:
    source = f"def f(self, ctx):\n    {line.format(name=name)}\n"

    assert _found(source) == [(Surface.DATA_CONTEXT_METHOD, name)]


@pytest.mark.parametrize("hook", sorted(STRATEGY_HOOK_REPLACEMENTS))
@pytest.mark.parametrize(
    "source",
    [
        "class S:\n    def {hook}(self, *args):\n        pass\n",
        "class S:\n    @property\n    def {hook}(self):\n        return 'f'\n",
        "class S:\n    {hook} = 'f'\n",
        "class S:\n    {hook}: str\n",
        "class S:\n    if True:\n        def {hook}(self):\n            pass\n",
        "class S:\n    def __init__(self, v):\n        self.{hook} = v\n",
        "class S:\n    pass\nsetattr(S, '{hook}', print)\n",
    ],
)
def test_a_hook_is_found_however_it_is_bound(hook: str, source: str) -> None:
    assert _found(source.format(hook=hook)) == [(Surface.STRATEGY_HOOK, hook)]


@pytest.mark.parametrize(
    "source",
    [
        # The source's own members, locals and callables are not the framework's.
        "class M:\n    def f(self):\n        return self.activation\n",
        "class M:\n    def f(self, v):\n        self.activation = v\n",
        "class M:\n    def f(self):\n        return getattr(self, 'activation', None)\n",
        "class M:\n    def f(self):\n        return self.polymarket_url\n",
        "def f(w):\n    wallet_flow_field = w\n    return wallet_flow_field\n",
        "def f(polymarket_url):\n    return polymarket_url\ny = f(polymarket_url='u')\n",
        "class C:\n    polymarket_url: str\nrow = C(polymarket_url='u')\n",
        # Prose and unrelated strings.
        'def f():\n    """polymarket_wallet_net_yes_size_<wallet> is gone."""\n',
        'ROW = {"polymarket_url": 1}\n',
        "def f(ctx):\n    return ctx.get_wallet_positions('0xa')\n",
        "def (:\n",
    ],
)
def test_source_that_uses_nothing_removed_is_accepted(source: str) -> None:
    assert removed_surface_error(source) is None


@pytest.mark.parametrize(
    ("source", "name"),
    [
        (
            "class S:\n    def f(self, ctx):\n        self.activation = ctx.activation\n",
            "activation",
        ),
        (
            "class S:\n    def f(self, ctx, w, i):\n"
            "        if self.inherited_holding is None:\n"
            "            self.inherited_holding = ctx.inherited_holding(w, i)\n",
            "inherited_holding",
        ),
        (
            "class S:\n    @property\n    def activation(self):\n"
            "        return self._ctx.activation\n",
            "activation",
        ),
        (
            "def is_engine_produced(ctx, f):\n    return ctx.is_engine_produced(f)\n",
            "is_engine_produced",
        ),
        (
            "polymarket_url = 'u'\nPredictionContractSpec(polymarket_url=polymarket_url)\n",
            "polymarket_url",
        ),
        (
            "def mk(polymarket_url):\n"
            "    return PredictionContractSpec(polymarket_url=polymarket_url)\n",
            "polymarket_url",
        ),
        (
            "from rivus_sdk import PredictionContractSpec as P\nP(polymarket_url='u')\n",
            "polymarket_url",
        ),
        ("kw = dict(polymarket_url='u')\nPredictionContractSpec(**kw)\n", "polymarket_url"),
    ],
)
def test_a_same_named_binding_never_hides_a_use_of_the_removed_surface(
    source: str, name: str
) -> None:
    assert {use.name for use in refused_uses(source)} == {name}


@pytest.mark.parametrize(
    "source",
    [
        "class M:\n    def f(self):\n        return self.activation\n",
        "polymarket_url = 'u'\n",
        "def set_own_fill_view(view):\n    return view\n",
    ],
)
def test_a_name_that_may_be_the_sources_own_is_listed_but_not_refused(source: str) -> None:
    assert [use.own_name for use in removed_surface_uses(source)] == [True]
    assert removed_surface_error(source) is None


def test_a_wallet_flow_field_name_is_found_in_a_literal_and_an_f_string() -> None:
    source = (
        'A = "polymarket_wallet_net_yes_size_0xabc"\n'
        'def f(ctx, i, w):\n    return ctx.get_field(i, f"polymarket_wallet_net_yes_size_{w}", 1)\n'
    )

    assert [(u.surface, u.line) for u in removed_surface_uses(source)] == [
        (Surface.WALLET_FLOW_FIELD, 1),
        (Surface.WALLET_FLOW_FIELD, 3),
    ]


def test_the_refusal_names_each_use_with_its_line_and_replacement() -> None:
    source = (
        "def f(ctx, spec):\n"
        "    ctx.record_field_coverage_skip(field_name='f')\n"
        "    return spec.polymarket_url\n"
    )

    error = removed_surface_error(source)

    assert error is not None
    assert "line 2 uses `record_field_coverage_skip`" in error
    assert "record_partial_field_coverage_skip" in error
    assert "line 3 uses `polymarket_url`" in error
    assert "PredictionContractSpec.event_url" in error


@pytest.mark.parametrize("hook", sorted(STRATEGY_HOOK_REPLACEMENTS))
def test_an_engine_refuses_a_strategy_carrying_a_removed_hook(hook: str) -> None:
    class Stored:
        def target_intents(self, ctx: object, portfolio: object) -> list[object]:
            return []

    refuse_removed_hooks(Stored())
    setattr(Stored, hook, lambda self, *args: None)

    with pytest.raises(RemovedStrategyHookError, match=hook):
        TradingEngine(Stored(), execution_adapter=None)


@pytest.mark.parametrize(
    ("source", "names"),
    [
        (
            "from rivus_sdk import TradingIntent, WeightBasis\n"
            "TradingIntent(i, Side.SHORT, target_weight=0.02, weight_basis=WeightBasis.NOTIONAL)\n",
            {"WeightBasis", "weight_basis"},
        ),
        ("import rivus_sdk\nb = rivus_sdk.WeightBasis.MONEY_AT_RISK\n", {"WeightBasis"}),
        ("kw = dict(weight_basis='notional')\nTradingIntent(i, s, **kw)\n", {"weight_basis"}),
    ],
)
def test_a_trading_intent_weight_basis_is_refused(source: str, names: set[str]) -> None:
    assert {use.name for use in refused_uses(source)} == names
    assert all(use.surface is Surface.TRADING_INTENT_FIELD for use in refused_uses(source))


def test_a_sources_own_weight_basis_is_not_refused() -> None:
    source = (
        "class WeightBasis:\n    pass\n"
        "def size(weight_basis):\n    return WeightBasis\n"
        "size(weight_basis=1)\n"
    )

    assert removed_surface_error(source) is None
