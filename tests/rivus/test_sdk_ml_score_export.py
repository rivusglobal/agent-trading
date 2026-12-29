"""A submitted strategy can read the promoted model score through ``rivus_sdk``."""

from __future__ import annotations

import rivus_sdk
from rivus.core.research.ml import model_alpha_family
from rivus.core.strategies.validation.ast_validator import SDK_NAMES, validate_strategy_ast
from rivus.core.strategies.validation.pipeline_call_binding import preflight_pipeline_call_binding
from rivus.core.strategies.validation.static_interface import static_interface_error

_SOURCE = """
from rivus_sdk import ML_SCORE_FEATURE_NAME, DataContext, MLModelAlphaFamily, Portfolio


class Reader:
    def __init__(self, instruments, model_store, model_version):
        self._family = MLModelAlphaFamily(
            model_version, instruments, model_store, rebalance_bars=24
        )

    def required_warmup_bars(self):
        return {"1h": 51}

    def target_intents(self, ctx: DataContext, portfolio: Portfolio):
        scores = self._family.compute(ctx)
        [row[ML_SCORE_FEATURE_NAME] for row in scores.values()]
        return []
"""


def test_submitted_strategy_may_import_the_model_family() -> None:
    assert validate_strategy_ast(_SOURCE) is None
    assert static_interface_error(_SOURCE, "Reader") is None
    assert preflight_pipeline_call_binding(_SOURCE) is None
    assert rivus_sdk.MLModelAlphaFamily is model_alpha_family.MLModelAlphaFamily
    assert rivus_sdk.ML_SCORE_FEATURE_NAME == model_alpha_family.ML_SCORE_FEATURE_NAME


def test_validator_names_match_the_sdk_exports() -> None:
    assert SDK_NAMES == set(rivus_sdk.__all__)
