"""DiagnosticsStore — JSON persistence for DiagnosticsReport."""

from __future__ import annotations

import json
import math
from collections.abc import Iterable
from typing import TYPE_CHECKING, ClassVar, Optional

from rivus.core.infra.storage.store_base import KeyedStore
from rivus.core.market_data import paths as market_paths
from rivus.core.research.ml.constant import IC_DEFINITION_FIELD
from rivus.core.research.ml.diagnostics import DiagnosticsReport, FoldDiagnostics, LossCurvePoint
from rivus.core.research.ml.types import IcDefinition

if TYPE_CHECKING:
    from rivus.core.infra.storage.base import StorageBackend


def diagnostics_store_prefix(user_id: str, worldview_id: str) -> str:
    """Durable key prefix for one user/worldview's diagnostics, mirroring
    ``model_store_prefix``.

    Partitioned by user because ``model_version`` hashes no ``user_id``: two users
    training one worldview with default settings get the SAME hash, and a global key
    would overwrite and leak reports.
    """
    if not user_id or not worldview_id:
        raise ValueError("user_id and worldview_id are both required")
    return f"diagnostics/{user_id}/{worldview_id}"


class DiagnosticsStore(KeyedStore):
    """Reads and writes DiagnosticsReport to disk as JSON.

    Durable mode REQUIRES ``user_id`` + ``worldview_id`` so reports are
    partitioned per user/worldview — ``model_version`` hashes collide across
    users on a shared worldview, so a global key would leak/overwrite reports
    (see ``diagnostics_store_prefix``).
    """

    # The class PREFIX is informational only; the per-instance prefix is
    # always derived in __init__ (partitioned durable prefix, or empty for tests).
    PREFIX: ClassVar[str] = "diagnostics"

    def __init__(
        self,
        strategy_name: str = "ml_csm_v1",
        backend: Optional["StorageBackend"] = None,
        *,
        user_id: Optional[str] = None,
        worldview_id: Optional[str] = None,
    ) -> None:
        self._strategy_name = strategy_name
        if backend is not None:
            super().__init__(backend)
            self._prefix_override = ""
        else:
            if not user_id or not worldview_id:
                raise ValueError(
                    "DiagnosticsStore durable mode requires user_id and worldview_id "
                    "to partition reports per user/worldview — model_version hashes "
                    "collide across users on a shared worldview. Pass a backend instead "
                    "for test/root-relative access."
                )

            super().__init__(market_paths.get_storage_backend())
            self._prefix_override = diagnostics_store_prefix(user_id, worldview_id)

    @property
    def _prefix(self) -> str:
        return self._resolved_prefix

    def _key(self, model_version: str) -> str:
        return self._join_key(model_version, "diagnostics.json")

    def exists(self, model_version: str) -> bool:
        return self._backend.exists(self._key(model_version))

    def save(self, report: DiagnosticsReport) -> str:
        """Save a DiagnosticsReport as JSON."""
        key = self._key(report.model_version)
        data = _report_to_dict(report)
        json_bytes = json.dumps(data, indent=2, allow_nan=False).encode("utf-8")
        self._backend.write_bytes(key, json_bytes)
        return key

    def load(self, model_version: str) -> DiagnosticsReport:
        """
        Load and reconstruct a DiagnosticsReport from JSON.

        Raises:
            FileNotFoundError: if diagnostics.json does not exist.
        """
        key = self._key(model_version)
        if not self._backend.exists(key):
            raise FileNotFoundError(
                f"No diagnostics found for version '{model_version}'. Key: {key}"
            )
        raw = self._backend.read_bytes(key)
        data = json.loads(raw.decode("utf-8"))
        return _dict_to_report(data)


_NAN_SENTINEL = "__NaN__"
_INF_SENTINEL = "__Infinity__"
_NEG_INF_SENTINEL = "__-Infinity__"


def _encode_float(v: float) -> object:
    """Encode float, replacing NaN/Inf with string sentinels for JSON safety."""
    if math.isnan(v):
        return _NAN_SENTINEL
    if math.isinf(v):
        return _INF_SENTINEL if v > 0 else _NEG_INF_SENTINEL
    return v


def _decode_float(v: float | str) -> float:
    """Decode a possibly-sentinel value back to float."""
    if v == _NAN_SENTINEL:
        return float("nan")
    if v == _INF_SENTINEL:
        return float("inf")
    if v == _NEG_INF_SENTINEL:
        return float("-inf")
    return float(v)


def _encode_optional_float(v: Optional[float]) -> object:
    if v is None:
        return None
    return _encode_float(v)


def _decode_optional_float(v: float | str | None) -> Optional[float]:
    if v is None:
        return None
    return _decode_float(v)


def _loss_curve_to_list(curve: tuple[LossCurvePoint, ...]) -> list[dict]:
    return [
        {
            "round": p.round,
            "train_loss": _encode_float(p.train_loss),
            "val_loss": _encode_optional_float(p.val_loss),
        }
        for p in curve
    ]


def _list_to_loss_curve(raw: Iterable[object]) -> tuple[LossCurvePoint, ...]:
    if not raw:
        return ()
    points: list[LossCurvePoint] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        val = item.get("val_loss")
        points.append(
            LossCurvePoint(
                round=int(item.get("round", 0)),
                train_loss=_decode_float(item.get("train_loss", float("nan"))),
                val_loss=_decode_optional_float(val),
            )
        )
    return tuple(points)


def _fold_to_dict(fold: FoldDiagnostics) -> dict:
    return {
        "fold_idx": fold.fold_idx,
        "n_train": fold.n_train,
        "n_val": fold.n_val,
        "train_loss": _encode_float(fold.train_loss),
        "val_loss": _encode_float(fold.val_loss),
        "feature_importance_gain": [[n, _encode_float(v)] for n, v in fold.feature_importance_gain],
        "feature_importance_split": [[n, v] for n, v in fold.feature_importance_split],
        "val_ic": _encode_float(fold.val_ic),
        "val_ic_n_timestamps": fold.val_ic_n_timestamps,
        "val_ic_t_stat": _encode_float(fold.val_ic_t_stat),
        "label_horizon_bars": fold.label_horizon_bars,
        "train_ic": _encode_float(fold.train_ic),
        "best_iteration": fold.best_iteration,
        "n_estimators_used": fold.n_estimators_used,
        "early_stopping": fold.early_stopping,
        "train_start_ts": fold.train_start_ts,
        "train_end_ts": fold.train_end_ts,
        "val_start_ts": fold.val_start_ts,
        "val_end_ts": fold.val_end_ts,
        "loss_curve": _loss_curve_to_list(fold.loss_curve),
        "elapsed_s": _encode_optional_float(fold.elapsed_s),
        "n_seeds": fold.n_seeds,
        "seed_val_ics": [_encode_float(v) for v in fold.seed_val_ics],
        "seed_val_ic_std": _encode_optional_float(fold.seed_val_ic_std),
        "val_pred_rank_autocorr": _encode_optional_float(fold.val_pred_rank_autocorr),
        "skipped_instruments": [[i, e] for i, e in fold.skipped_instruments],
    }


def _dict_to_fold(d: dict) -> FoldDiagnostics:
    return FoldDiagnostics(
        fold_idx=d["fold_idx"],
        n_train=d["n_train"],
        n_val=d.get("n_val"),
        train_loss=_decode_float(d["train_loss"]),
        val_loss=_decode_float(d["val_loss"]),
        feature_importance_gain=tuple(
            (name, _decode_float(val)) for name, val in d["feature_importance_gain"]
        ),
        feature_importance_split=tuple(
            (name, int(val)) for name, val in d["feature_importance_split"]
        ),
        val_ic=_decode_float(d.get("val_ic", float("nan"))),
        val_ic_n_timestamps=d.get("val_ic_n_timestamps"),
        val_ic_t_stat=_decode_float(d.get("val_ic_t_stat", float("nan"))),
        label_horizon_bars=d.get("label_horizon_bars"),
        train_ic=_decode_float(d.get("train_ic", float("nan"))),
        best_iteration=d.get("best_iteration"),
        n_estimators_used=d.get("n_estimators_used"),
        early_stopping=d.get("early_stopping"),
        train_start_ts=d.get("train_start_ts"),
        train_end_ts=d.get("train_end_ts"),
        val_start_ts=d.get("val_start_ts"),
        val_end_ts=d.get("val_end_ts"),
        loss_curve=_list_to_loss_curve(d.get("loss_curve") or ()),
        elapsed_s=_decode_optional_float(d.get("elapsed_s")),
        n_seeds=d.get("n_seeds"),
        seed_val_ics=tuple(_decode_float(v) for v in (d.get("seed_val_ics") or ())),
        seed_val_ic_std=_decode_optional_float(d.get("seed_val_ic_std")),
        val_pred_rank_autocorr=_decode_optional_float(d.get("val_pred_rank_autocorr")),
        skipped_instruments=tuple((i, e) for i, e in (d.get("skipped_instruments") or ())),
    )


def _report_to_dict(report: DiagnosticsReport) -> dict:
    return {
        "model_version": report.model_version,
        "label_type": report.label_type,
        "n_instruments": report.n_instruments,
        "n_total_samples": report.n_total_samples,
        "target_stats": [_encode_float(v) for v in report.target_stats],
        "fold_diagnostics": [_fold_to_dict(f) for f in report.fold_diagnostics],
        "per_instrument_ic": [[name, _encode_float(val)] for name, val in report.per_instrument_ic],
        "feature_stability": [[name, _encode_float(val)] for name, val in report.feature_stability],
        "overfitting_score": _encode_float(report.overfitting_score),
        "overfitting_flags": list(report.overfitting_flags),
        "mean_val_ic": _encode_float(report.mean_val_ic),
        IC_DEFINITION_FIELD: report.ic_definition.value,
        "training_job_id": report.training_job_id,
        "model_cache_hit": bool(report.model_cache_hit),
        "reused_from_job": report.reused_from_job,
        "n_folds_scheduled": report.n_folds_scheduled,
        "n_folds_completed": report.n_folds_completed,
        "skipped_folds": [
            {"fold_index": int(i), "reason": str(r)} for i, r in report.skipped_folds
        ],
        "n_folds_below_min_samples": report.n_folds_below_min_samples,
        "n_folds_unmeasured": report.n_folds_unmeasured,
        "folds_without_metrics": [
            {"fold_index": int(i), "reason": str(r)} for i, r in report.folds_without_metrics
        ],
    }


def _dict_to_report(d: dict) -> DiagnosticsReport:
    return DiagnosticsReport(
        model_version=d["model_version"],
        label_type=d["label_type"],
        n_instruments=d["n_instruments"],
        n_total_samples=d["n_total_samples"],
        target_stats=tuple(_decode_float(v) for v in d["target_stats"]),
        fold_diagnostics=tuple(_dict_to_fold(f) for f in d["fold_diagnostics"]),
        per_instrument_ic=tuple((name, _decode_float(val)) for name, val in d["per_instrument_ic"]),
        feature_stability=tuple((name, _decode_float(val)) for name, val in d["feature_stability"]),
        overfitting_score=_decode_float(d["overfitting_score"]),
        overfitting_flags=tuple(d["overfitting_flags"]),
        mean_val_ic=_decode_float(d.get("mean_val_ic", float("nan"))),
        # A report saved before the field existed is per_instrument_v1.
        ic_definition=IcDefinition.from_record(d.get(IC_DEFINITION_FIELD)),
        # Reports saved before lineage fields existed carry none of them.
        training_job_id=d.get("training_job_id"),
        model_cache_hit=bool(d.get("model_cache_hit", False)),
        reused_from_job=d.get("reused_from_job"),
        # Reports saved before fold accounting existed carry none of it (unknown, not zero).
        n_folds_scheduled=d.get("n_folds_scheduled"),
        n_folds_completed=d.get("n_folds_completed"),
        skipped_folds=tuple(
            (int(f["fold_index"]), str(f["reason"])) for f in (d.get("skipped_folds") or ())
        ),
        n_folds_below_min_samples=d.get("n_folds_below_min_samples"),
        n_folds_unmeasured=d.get("n_folds_unmeasured"),
        folds_without_metrics=tuple(
            (int(f["fold_index"]), str(f["reason"])) for f in (d.get("folds_without_metrics") or ())
        ),
    )
