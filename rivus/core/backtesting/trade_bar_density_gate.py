"""Fail-loud gate for degraded Polymarket bar density in backtests.

Degraded density (e.g. a densification asymmetry) yields a plausible but invalid result, so
both the eager (``BacktestExecutor.prepare``) and streaming (``_prepare_streaming``) paths
call this with the SAME threshold and logic.

The ratio is per instrument over the interior from the first real trade to ``bounded_end``,
NOT over ``(market_start, expiry)``, which would false-fail short contracts with onboarding
lag. Densified output scores exactly 1.0 by construction (including a contract that stops
trading early); sparse output scores about its raw trade density.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import List, Mapping, Tuple

from rivus.core.backtesting.windowed_bar_source import RealizedBarCoverage
from rivus.core.market_data.closure.universe_skip import display_id
from rivus.core.prediction_markets.constant import PREDICTION_FREQUENCY_DELTAS
from rivus.core.prediction_markets.contracts.fetch_window import contract_fetch_window
from rivus.core.prediction_markets.contracts.prediction_contract_spec import PredictionContractSpec
from rivus.core.prediction_markets.data.trade_bar_densify import iter_complete_bucket_starts

# Reference points (see module docstring for why this is a different metric
# than the raw evidenced 99.8%/31.4% aggregate figures):
#   - Correctly densified run: ratio == 1.0 exactly (zero interior gaps by
#     construction from the first realized bar onward).
#   - A broken/streaming run: a per-instrument interior-completeness ratio on the same
#     (undensified) data is far under any threshold in the 0.5-0.9 range.
# 0.90 leaves wide margin below the healthy value (1.0) to absorb the
# acknowledged small endpoint-arithmetic slop (boundary-reference
# off-by-one; bucket-grid endpoint inclusivity — at most a handful of buckets
# against windows of hundreds to hundreds of thousands of buckets) while
# staying far above anything the broken streaming path produces.
TRADE_BAR_DENSITY_MIN_RATIO: float = 0.90

# A systemic density failure can violate most of a large universe (the
# evidenced job had 166 instruments) at once. An unbounded per-instrument
# detail list would blow past the batch/log-tail error-message budget
# (MAX_BACKTEST_BATCH_ERROR_CHARS = 4096) and truncate mid-message, losing the
# leading facts. Cap the detail list to the worst N by ratio; the leading
# summary count is unaffected by truncation.
_MAX_DETAILED_VIOLATIONS = 10


@dataclass(frozen=True)
class BarDensityViolation:
    """One ``(instrument, frequency)`` whose realized density is below minimum."""

    instrument_id: str
    frequency: str
    realized: int
    expected: int
    ratio: float


def check_trade_bar_density(
    realized: Mapping[Tuple[str, str], RealizedBarCoverage],
    contract_specs: Mapping[str, PredictionContractSpec],
    window_start: datetime,
    window_end: datetime,
) -> None:
    """Raise loud if any Polymarket instrument's realized bar density is degraded.

    The backtest executor does not call this: it reads
    :func:`trade_bar_density_violations` and skips a degraded trading contract (standing
    order 13, ``density_skip``). A direct caller keeps this fail-loud contract.

    Non-Polymarket keys in ``realized`` are ignored (this gate is Polymarket-
    specific — densification asymmetry is a Polymarket-only bug). No fallback,
    no silent downsampling, no ``allow_sparse`` escape hatch: a violation always
    raises.
    ``realized`` is measured on engine-visible (post-densify) bars.
    """
    violations = trade_bar_density_violations(realized, contract_specs, window_start, window_end)
    if violations:
        raise RuntimeError(format_density_violations(violations))


def trade_bar_density_violations(
    realized: Mapping[Tuple[str, str], RealizedBarCoverage],
    contract_specs: Mapping[str, PredictionContractSpec],
    window_start: datetime,
    window_end: datetime,
) -> List[BarDensityViolation]:
    """Every ``(instrument, frequency)`` below ``TRADE_BAR_DENSITY_MIN_RATIO``; no raise for
    it.

    Still raises ``RuntimeError`` for a resolution bug (a Polymarket key with no resolved spec, or a
    non-positive expected count): those are not about one thin contract.
    """
    violations: List[BarDensityViolation] = []
    for (instrument_id, frequency), coverage in realized.items():
        if not instrument_id.startswith("polymarket:"):
            continue
        spec = contract_specs.get(instrument_id)
        if spec is None:
            raise RuntimeError(
                "Polymarket bar density gate requires a resolved contract spec "
                f"for {instrument_id!r}; none found among {sorted(contract_specs)}."
            )
        expected = _expected_interior_bar_count(
            spec, frequency, window_start, window_end, coverage.first_close
        )
        ratio = coverage.count / expected
        if ratio < TRADE_BAR_DENSITY_MIN_RATIO:
            violations.append(
                BarDensityViolation(
                    instrument_id=instrument_id,
                    frequency=frequency,
                    realized=coverage.count,
                    expected=expected,
                    ratio=ratio,
                )
            )
    return violations


def _expected_interior_bar_count(
    spec: PredictionContractSpec,
    frequency: str,
    window_start: datetime,
    window_end: datetime,
    first_realized_close: datetime,
) -> int:
    """Bucket-grid count over ``[first_realized_close, bounded_end)``.

    ``bounded_end`` is from :func:`contract_fetch_window` (never past ``expiry``). The anchor
    bucket is included by passing ``first_realized_close - bucket_delta`` as the lower bound.

    Raises:
        RuntimeError: the expected count is not positive. Unreachable while callers keep their
            non-empty-bars precondition; guarded because that invariant spans three files.
    """
    _, bounded_end = contract_fetch_window(spec, window_start, window_end)
    bucket_delta = PREDICTION_FREQUENCY_DELTAS[frequency]
    expected = len(
        iter_complete_bucket_starts(first_realized_close - bucket_delta, bounded_end, bucket_delta)
    )
    if expected <= 0:
        raise RuntimeError(
            f"Prediction trade-bar density gate computed a non-positive expected bar "
            f"count ({expected}) for {spec.instrument_id!r} @ {frequency!r}: "
            f"first_realized_close={first_realized_close.isoformat()}, "
            f"bounded_end={bounded_end.isoformat()}. first_realized_close must be "
            "a real, in-window bucket close at or before bounded_end — this "
            "indicates a resolution bug upstream (a RealizedBarCoverage was "
            "built from a bucket outside the contract's fetch-bounded window), "
            "not a density violation to report normally."
        )
    return expected


def format_density_violations(violations: List[BarDensityViolation]) -> str:
    ordered = sorted(violations, key=lambda v: v.ratio)
    shown = ordered[:_MAX_DETAILED_VIOLATIONS]
    remaining = len(ordered) - len(shown)
    detail = "; ".join(
        f"{display_id(v.instrument_id)}@{display_id(v.frequency)}: {v.realized}/{v.expected} bars "
        f"({v.ratio:.1%}, min {TRADE_BAR_DENSITY_MIN_RATIO:.0%})"
        for v in shown
    )
    if remaining > 0:
        detail += f"; +{remaining} more"
    return (
        f"Prediction trade-bar density below minimum for {len(violations)} "
        f"instrument(s)/frequency pair(s): {detail}. Engine-visible "
        "(post-densify) bar count over the interior window from each "
        "instrument's first realized bar is far short of the tradeable-window "
        "expectation for that span — refusing to run a backtest on degraded "
        "bar data (no fallback, no silent downsampling)."
    )
