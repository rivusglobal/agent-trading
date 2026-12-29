"""DiagnosticsRenderer — console and JSON rendering for DiagnosticsReport."""

from __future__ import annotations

import math
from typing import List

from rivus.core.research.ml.diagnostics import (
    FEATURE_CV_MAX,
    IC_MIN_THRESHOLD,
    OVERFIT_FAIL,
    OVERFIT_WARN,
    DiagnosticsReport,
    FoldDiagnostics,
)


class DiagnosticsRenderer:
    """Renders a DiagnosticsReport as formatted console text or a JSON-ready dict."""

    @staticmethod
    def render_console(report: DiagnosticsReport) -> str:
        """Multi-section formatted text output for terminal display."""
        lines: List[str] = []
        lines.extend(_header_section(report))
        lines.extend(_target_section(report))
        lines.extend(_feature_importance_section(report))
        lines.extend(_per_instrument_ic_section(report))
        lines.extend(_fold_section(report))
        lines.extend(_overfitting_section(report))
        return "\n".join(lines)

    @staticmethod
    def render_json(report: DiagnosticsReport) -> dict:
        """Convert DiagnosticsReport to a JSON-serializable dict (no file I/O)."""
        return {
            "model_version": report.model_version,
            "label_type": report.label_type,
            "n_instruments": report.n_instruments,
            "n_total_samples": report.n_total_samples,
            "target_stats": list(report.target_stats),
            "fold_diagnostics": [_fold_dict(f) for f in report.fold_diagnostics],
            "per_instrument_ic": [[n, v] for n, v in report.per_instrument_ic],
            "feature_stability": [[n, v] for n, v in report.feature_stability],
            "overfitting_score": report.overfitting_score,
            "overfitting_flags": list(report.overfitting_flags),
        }


def _header_section(report: DiagnosticsReport) -> List[str]:
    return [
        "",
        "=" * 50,
        "  ML Training Diagnostics",
        "=" * 50,
        (
            f"Model: {report.model_version}  |  Label: {report.label_type}"
            f"  |  Samples: {report.n_total_samples}  |  Instruments: {report.n_instruments}"
        ),
        "",
    ]


def _target_section(report: DiagnosticsReport) -> List[str]:
    lines = ["-" * 40, "  Target Distribution", "-" * 40]
    if len(report.target_stats) >= 7:
        mean, std, skew, kurtosis, ymin, ymax, pct_pos = report.target_stats[:7]
        lines.append(
            f"Mean: {_fmt(mean)}  Std: {_fmt(std)}"
            f"  Skew: {_fmt(skew, 2)}  Kurtosis: {_fmt(kurtosis, 2)}"
        )
        lines.append(f"Min: {_fmt(ymin)}  Max: {_fmt(ymax)}  % Positive: {_fmt_pct(pct_pos)}")
    lines.append("")
    return lines


def _feature_importance_section(report: DiagnosticsReport) -> List[str]:
    lines = ["-" * 40, "  Feature Importance (Top 10 by Gain)", "-" * 40]
    stability_dict = dict(report.feature_stability)
    gain_items = _aggregate_gain(report.fold_diagnostics)
    top_10 = sorted(gain_items.items(), key=lambda x: x[1], reverse=True)[:10]
    lines.append(f"{'Rank':<6}{'Feature':<24}{'Gain':<10}{'Stability(CV)'}")
    for rank, (name, gain) in enumerate(top_10, 1):
        cv = stability_dict.get(name, float("nan"))
        marker = _cv_marker(cv)
        lines.append(f" {rank:<5}{name:<24}{_fmt(gain):<10}{_fmt(cv, 2)} {marker}")
    lines.append(f"  (stable CV<{FEATURE_CV_MAX:.1f}, unstable CV>={FEATURE_CV_MAX:.1f})")
    lines.append("")
    return lines


def _per_instrument_ic_section(report: DiagnosticsReport) -> List[str]:
    lines = ["-" * 40, "  Per-Instrument IC", "-" * 40]
    lines.append(f"{'Instrument':<28}{'Spearman IC'}")
    for name, ic in report.per_instrument_ic:
        marker = ""
        if abs(ic) < IC_MIN_THRESHOLD:
            marker = f" (below {IC_MIN_THRESHOLD} threshold)"
        status = _ic_marker(ic)
        lines.append(f"{name:<28}{_fmt(ic)} {status}{marker}")
    lines.append("")
    return lines


def _fold_section(report: DiagnosticsReport) -> List[str]:
    lines = ["-" * 40, "  Fold-over-Fold", "-" * 40]
    lines.append(
        f"{'Fold':<6}{'Train':<10}{'Train Loss':<13}{'Val Loss':<11}"
        f"{'Train IC':<11}{'Val IC':<9}{'Gap%'}"
    )
    for fold in report.fold_diagnostics:
        gap_pct = _gap_pct(fold.train_loss, fold.val_loss)
        lines.append(
            f" {fold.fold_idx:<5}{fold.n_train:<10}"
            f"{_fmt(fold.train_loss):<13}{_fmt(fold.val_loss):<11}"
            f"{_fmt(fold.train_ic):<11}{_fmt(fold.val_ic):<9}{gap_pct}"
        )
    lines.append("")
    return lines


def _overfitting_section(report: DiagnosticsReport) -> List[str]:
    lines = ["-" * 40, "  Overfitting Assessment", "-" * 40]
    verdict = _verdict(report.overfitting_score)
    lines.append(f"Score: {report.overfitting_score:.2f} / 1.00  ->  {verdict}")
    if report.overfitting_flags:
        lines.append("Flags:")
        for flag in report.overfitting_flags:
            lines.append(f"  - {flag}")
    else:
        lines.append("Flags: (none)")
    lines.append("")
    return lines


def _fmt(v: float, decimals: int = 4) -> str:
    """Format a float, handling NaN/Inf gracefully."""
    if math.isnan(v):
        return "NaN"
    if math.isinf(v):
        return "Inf" if v > 0 else "-Inf"
    return f"{v:.{decimals}f}"


def _fmt_pct(v: float) -> str:
    """Format a 0-1 ratio as a percentage string."""
    if math.isnan(v):
        return "NaN"
    return f"{v * 100:.1f}%"


def _cv_marker(cv: float) -> str:
    if math.isinf(cv) or cv >= FEATURE_CV_MAX:
        return "!!"
    return "ok"


def _ic_marker(ic: float) -> str:
    if abs(ic) < IC_MIN_THRESHOLD:
        return "!!"
    return "ok"


def _gap_pct(train_loss: float, val_loss: float) -> str:
    if math.isnan(train_loss) or math.isnan(val_loss) or train_loss == 0:
        return "N/A"
    pct = (val_loss - train_loss) / abs(train_loss) * 100
    return f"{pct:.1f}%"


def _verdict(score: float) -> str:
    if score >= OVERFIT_FAIL:
        return "FAIL"
    if score >= OVERFIT_WARN:
        return "WARN"
    return "PASS"


def _aggregate_gain(folds: tuple) -> dict:
    """Average gain importance across all folds per feature."""
    totals: dict = {}
    counts: dict = {}
    for fold in folds:
        for name, val in fold.feature_importance_gain:
            totals[name] = totals.get(name, 0.0) + val
            counts[name] = counts.get(name, 0) + 1
    return {name: totals[name] / counts[name] for name in totals}


def _fold_dict(fold: FoldDiagnostics) -> dict:
    return {
        "fold_idx": fold.fold_idx,
        "n_train": fold.n_train,
        "n_val": fold.n_val,
        "train_loss": fold.train_loss,
        "val_loss": fold.val_loss,
        "val_ic": fold.val_ic,
        "train_ic": fold.train_ic,
        "best_iteration": fold.best_iteration,
        "n_estimators_used": fold.n_estimators_used,
        "early_stopping": fold.early_stopping,
        "train_start_ts": fold.train_start_ts,
        "train_end_ts": fold.train_end_ts,
        "val_start_ts": fold.val_start_ts,
        "val_end_ts": fold.val_end_ts,
        "loss_curve": [
            {"round": p.round, "train_loss": p.train_loss, "val_loss": p.val_loss}
            for p in fold.loss_curve
        ],
        "elapsed_s": fold.elapsed_s,
        "n_seeds": fold.n_seeds,
        "seed_val_ics": list(fold.seed_val_ics),
        "seed_val_ic_std": fold.seed_val_ic_std,
        "val_pred_rank_autocorr": fold.val_pred_rank_autocorr,
        "feature_importance_gain": [[n, v] for n, v in fold.feature_importance_gain],
        "feature_importance_split": [[n, v] for n, v in fold.feature_importance_split],
    }
