"""Stored and config documents with a wrongly typed field are refused, not carried through."""

from datetime import datetime, timezone
from pathlib import Path

import pytest

from rivus.core.backtesting.funding_requirements import config_needs_funding
from rivus.core.market_data.closure.types import (
    DataManifestStatus,
    SourceManifest,
    StagedDataSource,
)
from rivus.core.prediction_markets.discovery.nba_universe_filter_spec import NbaUniverseFilter
from rivus.core.prediction_markets.discovery.prediction_universe_filter import (
    PredictionUniverseFilter,
)
from rivus.core.research.features.group import FeatureGroup, FeatureGroupRunner
from rivus.core.trading.live.state_records import deserialize_trade


def _row(**changes: object) -> dict[str, object]:
    return {
        "source": next(iter(StagedDataSource)).value,
        "status": next(iter(DataManifestStatus)).value,
        "file_count": 2,
        "total_bytes": "10",
        "sha256": "abc",
        "reason": None,
        **changes,
    }


def test_a_stored_source_manifest_reads_its_numbers() -> None:
    manifest = SourceManifest.from_dict(_row())
    assert (manifest.file_count, manifest.total_bytes, manifest.sha256) == (2, 10, "abc")


@pytest.mark.parametrize("changes", [{"sha256": 5}, {"source": 5}, {"file_count": [2]}])
def test_a_wrongly_typed_stored_field_is_refused(changes: dict[str, object]) -> None:
    with pytest.raises((TypeError, ValueError)):
        SourceManifest.from_dict(_row(**changes))


@pytest.mark.parametrize(
    "params,needed",
    [
        ({}, False),
        ({"funding_blend_weight": 0.2}, True),
        ({"sub_strategy_configs": [{"params": {"funding_blend_weight": None}}]}, False),
        ({"sub_strategy_configs": [{"params": {"funding_dispersion_gate_enabled": True}}]}, True),
    ],
)
def test_funding_is_needed_only_when_a_weight_or_gate_asks_for_it(
    params: dict[str, object], needed: bool
) -> None:
    assert config_needs_funding("some_strategy", params) is needed


def test_a_text_funding_weight_is_refused() -> None:
    with pytest.raises(TypeError):
        config_needs_funding("some_strategy", {"funding_blend_weight": "0.2"})


@pytest.mark.parametrize(
    "load,document",
    [
        (NbaUniverseFilter.from_dict, {"game_types": "playoff"}),
        (NbaUniverseFilter.from_dict, {"teams": "BOS"}),
        (PredictionUniverseFilter.from_dict, {"underlying": 5}),
    ],
)
def test_a_wrongly_typed_universe_filter_is_refused(load, document: dict[str, object]) -> None:
    with pytest.raises((TypeError, ValueError)):
        load(document)


def test_a_wal_line_with_numeric_ids_still_replays_the_fill() -> None:
    line = {
        "trade_id": 7,
        "instrument_id": "BTC-USD",
        "timestamp": datetime(2026, 1, 2, tzinfo=timezone.utc).isoformat(),
        "quantity": "1",
        "price": "100",
    }
    assert deserialize_trade(line).trade_id == "7"


def test_a_feature_module_without_the_two_functions_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "incomplete_feature_module.py").write_text("def get_feature_names(): return []\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    group = FeatureGroup(name="g", mode="python_code", module_path="incomplete_feature_module")
    with pytest.raises(TypeError, match="calculate_features"):
        FeatureGroupRunner.run(group, {})
