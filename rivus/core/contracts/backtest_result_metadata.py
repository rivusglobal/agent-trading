"""``BacktestResultMetadata``: worker-injected job/batch provenance for a backtest.

A zero-dependency leaf so ``rivus_config`` imports it without cycles; a declared
``RivusConfig`` field so it survives the JSON seam into the isolated child.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Final, Optional, Tuple

from rivus.core.contracts.untradable_span import UntradableSpan
from rivus.core.infra.wire_adapter import JsonObject

# The provenance fields that are a PROJECTION of the code identity
# frozen at submit, never resolved independently at result-write time. THE one
# definition of that set: the worker projects exactly these from the frozen
# normalized config, carries exactly these into this payload, and the API
# result adapter surfaces exactly these. A cross-check test
# (tests/rivus/test_backtest_reconcile.py) pins the agreement.
#
# ``strategy_identity_ref`` is the IDENTITY namespace and is deliberately NOT
# ``strategy_source_ref``, which is the registry FETCH key resolved separately
# from the runtime record (identity and fetch key are separate fields).
FROZEN_PROVENANCE_FIELD_NAMES: Final[Tuple[str, ...]] = (
    "strategy_identity_ref",
    "engine_build_hash",
    "strategy_closure_hash",
)

# Optional fields, in ``to_dict`` emission order. Kept as one tuple so the
# serializer and the "omit when None" rule below cannot drift from the field
# declarations.
_OPTIONAL_FIELD_NAMES: Final[Tuple[str, ...]] = (
    "parent_batch_id",
    "batch_child_index",
    "batch_semantics",
    "variant_id",
    "backtest_batch_parent_start",
    "backtest_batch_parent_end",
    "strategy_variant_id",
    "strategy_registry_user_id",
    "strategy_registry_worldview_id",
    "strategy_source_ref",
    "strategy_source_code_hash",
    "strategy_source_version_id",
    "strategy_source_rel_path",
    "strategy_identity_ref",
    "engine_build_hash",
    "strategy_closure_hash",
    "requested_universe_size",
    "effective_universe_size",
    "skipped_units",
    "partial_universe",
    "absent_optional_references",
    "untradable_spans",
    "traded_universe_size",
    "coverage_frequency",
    # Copied from the frozen worldview. Not strategy-code identity.
    "universe_exclusions",
    "universe_coverage_label",
    # BRIEF-4: the launch-time count actually run. Omitted when the launch did not measure it.
    "universe_resolved_size",
    # Which frozen per-date index membership the run used. Absent without one.
    "universe_membership_version",
    # Parent-measured share of member sessions with a staged bar. Absent when not measured.
    "universe_member_day_coverage",
)


@dataclass(frozen=True)
class BacktestResultMetadata:
    """Immutable job identity and batch/window provenance for one backtest result.

    The nine leading fields have no default: a missing one is a producer bug.
    ``batch_semantics`` is an opaque ``str`` because the enum lives in ``rivus.application``
    (cross-checked by a test).
    """

    job_id: str
    strategy_runtime_id: str
    strategy_id: str
    strategy_name: str
    user_id: str
    worldview_id: str
    backtest_start: str
    backtest_end: str
    backtest_results_subdir: str

    parent_batch_id: Optional[str] = None
    batch_child_index: Optional[int] = None
    batch_semantics: Optional[str] = None
    variant_id: Optional[str] = None
    backtest_batch_parent_start: Optional[str] = None
    backtest_batch_parent_end: Optional[str] = None
    strategy_variant_id: Optional[str] = None
    strategy_registry_user_id: Optional[str] = None
    strategy_registry_worldview_id: Optional[str] = None
    strategy_source_ref: Optional[str] = None
    strategy_source_code_hash: Optional[str] = None
    strategy_source_version_id: Optional[str] = None
    strategy_source_rel_path: Optional[str] = None
    strategy_identity_ref: Optional[str] = None
    engine_build_hash: Optional[str] = None
    strategy_closure_hash: Optional[str] = None
    # Standing order 13, stamped whenever an instrument is skipped (no bars, no faithful funding):
    # the universe asked for, the one actually run, the ``(instrument, reason)`` pairs excluded,
    # and whether the result is therefore a partial universe (not edge evidence unless re-run at
    # full coverage). All None when nothing was skipped.
    requested_universe_size: Optional[int] = None
    effective_universe_size: Optional[int] = None
    skipped_units: Optional[Tuple[Tuple[str, str], ...]] = None
    partial_universe: Optional[bool] = None
    # Worldview references marked optional that had no bars in the window (all-NaN
    # series). Listed apart from ``skipped_units``: they are not part of the traded universe.
    absent_optional_references: Optional[Tuple[str, ...]] = None
    # Spans where a traded instrument kept in the run has no bars (no trade there), and the traded
    # universe size they are counted against. None when every instrument has bars throughout.
    untradable_spans: Optional[Tuple[UntradableSpan, ...]] = None
    traded_universe_size: Optional[int] = None
    coverage_frequency: Optional[str] = None  # the primary frequency coverage is counted at
    # The worldview's fixed ex-ante exclusion list and its coverage label, when it has them.
    universe_exclusions: Optional[Tuple[str, ...]] = None
    universe_coverage_label: Optional[str] = None
    # Point-in-time membership label for this result. None only on a payload written
    # before the field existed. Companions may be null (no index, or not classified).
    universe_validity: Optional[str] = None
    universe_index_id: Optional[str] = None
    universe_coverage_ratio: Optional[float] = None
    universe_skip_count: Optional[int] = None
    universe_skip_reasons: Optional[Tuple[str, ...]] = None
    universe_source: Optional[str] = None
    # Launch-time instruments actually run after listing-truth skips and point-in-time narrowing
    # (BRIEF-4, beside ``universe_coverage_ratio``). None when the launch did not measure it.
    universe_resolved_size: Optional[int] = None
    universe_membership_version: Optional[str] = None
    universe_member_day_coverage: Optional[float] = None

    def to_dict(self) -> Dict[str, object]:
        """JSON-safe dict, OMITTING ``None`` optionals.

        Load-bearing: ``_enrich_backtest_result_summary`` uses ``metadata.setdefault``, so an
        emitted ``None`` would suppress the config-derived value and drop the field.
        """
        payload: Dict[str, object] = {
            "job_id": self.job_id,
            "strategy_runtime_id": self.strategy_runtime_id,
            "strategy_id": self.strategy_id,
            "strategy_name": self.strategy_name,
            "user_id": self.user_id,
            "worldview_id": self.worldview_id,
            "backtest_start": self.backtest_start,
            "backtest_end": self.backtest_end,
            "backtest_results_subdir": self.backtest_results_subdir,
        }
        for name in _OPTIONAL_FIELD_NAMES:
            value = getattr(self, name)
            if value is not None:
                if name == "skipped_units":
                    payload[name] = [list(unit) for unit in value]
                elif name == "untradable_spans":
                    payload[name] = [span.to_row() for span in value]
                elif name in ("universe_exclusions", "absent_optional_references"):
                    payload[name] = list(value)
                else:
                    payload[name] = value
        if self.universe_validity is not None:
            # Null companions stay present. Omitting them made a static list look
            # like it had no index field at all, and setdefault on the summary
            # cannot tell "nullable" from "never stamped".
            payload["universe_validity"] = self.universe_validity
            payload["universe_index_id"] = self.universe_index_id
            payload["universe_coverage_ratio"] = self.universe_coverage_ratio
            payload["universe_skip_count"] = self.universe_skip_count
            payload["universe_skip_reasons"] = (
                [] if self.universe_skip_reasons is None else list(self.universe_skip_reasons)
            )
            payload["universe_source"] = self.universe_source
        return payload


def backtest_result_metadata_from_dict(
    data: JsonObject,
) -> BacktestResultMetadata:
    """Reconstruct a ``BacktestResultMetadata`` from a serialized dict.

    Required keys are read with ``data["key"]`` so a missing one raises
    ``KeyError`` — no silent default. ``batch_child_index`` is coerced through
    ``int`` because a stored number arrives as ``Decimal``.
    """
    raw_index = data.get("batch_child_index")
    raw_skipped = data.get("skipped_units")
    raw_requested = data.get("requested_universe_size")
    raw_effective = data.get("effective_universe_size")
    raw_exclusions = data.get("universe_exclusions")
    raw_absent = data.get("absent_optional_references")
    raw_coverage = data.get("universe_coverage_label")
    raw_resolved = data.get("universe_resolved_size")
    raw_membership = data.get("universe_membership_version")
    raw_member_days = data.get("universe_member_day_coverage")
    raw_spans = data.get("untradable_spans")
    raw_traded = data.get("traded_universe_size")
    raw_frequency = data.get("coverage_frequency")
    return BacktestResultMetadata(
        job_id=str(data["job_id"]),
        strategy_runtime_id=str(data["strategy_runtime_id"]),
        strategy_id=str(data["strategy_id"]),
        strategy_name=str(data["strategy_name"]),
        user_id=str(data["user_id"]),
        worldview_id=str(data["worldview_id"]),
        backtest_start=str(data["backtest_start"]),
        backtest_end=str(data["backtest_end"]),
        backtest_results_subdir=str(data["backtest_results_subdir"]),
        parent_batch_id=data.get("parent_batch_id"),
        batch_child_index=None if raw_index is None else int(raw_index),
        batch_semantics=data.get("batch_semantics"),
        variant_id=data.get("variant_id"),
        backtest_batch_parent_start=data.get("backtest_batch_parent_start"),
        backtest_batch_parent_end=data.get("backtest_batch_parent_end"),
        strategy_variant_id=data.get("strategy_variant_id"),
        strategy_registry_user_id=data.get("strategy_registry_user_id"),
        strategy_registry_worldview_id=data.get("strategy_registry_worldview_id"),
        strategy_source_ref=data.get("strategy_source_ref"),
        strategy_source_code_hash=data.get("strategy_source_code_hash"),
        strategy_source_version_id=data.get("strategy_source_version_id"),
        strategy_source_rel_path=data.get("strategy_source_rel_path"),
        strategy_identity_ref=data.get("strategy_identity_ref"),
        engine_build_hash=data.get("engine_build_hash"),
        strategy_closure_hash=data.get("strategy_closure_hash"),
        requested_universe_size=None if raw_requested is None else int(raw_requested),
        effective_universe_size=None if raw_effective is None else int(raw_effective),
        skipped_units=(
            None if raw_skipped is None else tuple((str(s), str(r)) for s, r in raw_skipped)
        ),
        partial_universe=data.get("partial_universe"),
        absent_optional_references=(
            None if raw_absent is None else tuple(str(ref) for ref in raw_absent)
        ),
        untradable_spans=(
            None if raw_spans is None else tuple(UntradableSpan.from_row(r) for r in raw_spans)
        ),
        traded_universe_size=None if raw_traded is None else int(raw_traded),
        coverage_frequency=None if raw_frequency is None else str(raw_frequency),
        universe_exclusions=(
            None if raw_exclusions is None else tuple(str(ticker) for ticker in raw_exclusions)
        ),
        universe_coverage_label=None if raw_coverage is None else str(raw_coverage),
        universe_resolved_size=None if raw_resolved is None else int(raw_resolved),
        universe_membership_version=None if raw_membership is None else str(raw_membership),
        universe_member_day_coverage=(None if raw_member_days is None else float(raw_member_days)),
        **_universe_validity_kwargs(data),
    )


def _universe_validity_kwargs(
    data: JsonObject,
) -> Dict[str, Any]:
    """Universe-validity fields of a stored payload. A payload from before the field has none."""
    if data.get("universe_validity") is None:
        return {}
    ratio = data["universe_coverage_ratio"]
    return {
        "universe_validity": data["universe_validity"],
        "universe_index_id": data["universe_index_id"],
        "universe_coverage_ratio": None if ratio is None else float(ratio),
        "universe_skip_count": data["universe_skip_count"],
        "universe_skip_reasons": tuple(data["universe_skip_reasons"]),
        "universe_source": data["universe_source"],
    }
