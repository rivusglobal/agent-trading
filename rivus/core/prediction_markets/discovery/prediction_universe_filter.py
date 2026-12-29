"""PredictionUniverseFilter — declarative filter for the prediction-contract universe."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import List, Mapping, Optional

from rivus.core.infra.numeric_coerce import to_int
from rivus.core.infra.storage.block_field import optional_stored_text
from rivus.core.prediction_markets.contracts.prediction_contract_spec import (
    PredictionContractSpec,
    direction_window_start,
)
from rivus.core.prediction_markets.contracts.types import PredictionContractSubtype


class NoCurrentDirectionContractError(ValueError):
    """The catalog has not exposed the contract for the current question window."""


@dataclass(frozen=True)
class PredictionUniverseFilter:
    """Declarative filter over the prediction-contract spec catalog.

    Attributes:
        underlying: Match ``spec.underlying`` exactly. ``None`` = any.
        contract_subtype: Match ``spec.contract_subtype`` exactly. ``None`` = any.
        min_expiry_days_from_backtest_start: Minimum days between the
            backtest start and the spec's expiry. Specs expiring sooner than
            this are dropped. Default 0 (no minimum).
        max_contracts: Optional hard cap on the number of contracts returned
            after sorting by expiry ascending. ``None`` = no cap.
        min_duration_minutes: For ``direction`` contracts — reject specs whose
            ``duration_minutes`` is ``None`` or below this value. ``None`` = no
            minimum (existing behavior preserved).
        max_duration_minutes: For ``direction`` contracts — reject specs whose
            ``duration_minutes`` is ``None`` or above this value. ``None`` = no
            maximum (existing behavior preserved).
    """

    underlying: Optional[str]
    contract_subtype: Optional[str]
    min_expiry_days_from_backtest_start: int = 0
    max_contracts: Optional[int] = None
    min_duration_minutes: Optional[int] = None
    max_duration_minutes: Optional[int] = None

    def matches(
        self,
        spec: PredictionContractSpec,
        backtest_start: datetime,
    ) -> bool:
        """Return True if ``spec`` passes every predicate."""
        if self.underlying is not None and spec.underlying != self.underlying:
            return False
        if self.contract_subtype is not None and spec.contract_subtype != self.contract_subtype:
            return False
        if self.min_expiry_days_from_backtest_start > 0:
            min_expiry = backtest_start + timedelta(days=self.min_expiry_days_from_backtest_start)
            if spec.expiry < min_expiry:
                return False
        if self.min_duration_minutes is not None:
            if spec.duration_minutes is None or spec.duration_minutes < self.min_duration_minutes:
                return False
        if self.max_duration_minutes is not None:
            if spec.duration_minutes is None or spec.duration_minutes > self.max_duration_minutes:
                return False
        return True

    @classmethod
    def from_dict(cls, d: Mapping[str, object]) -> "PredictionUniverseFilter":
        """Build from a plain dict (typically from a JSON config block).

        ``max_contracts`` is coerced to ``int`` so a JSON-loaded ``5.0`` still
        produces a valid slice index (otherwise ``list[:5.0]`` raises
        ``TypeError`` at apply time).
        """
        raw_max = d.get("max_contracts")
        raw_min_dur = d.get("min_duration_minutes")
        raw_max_dur = d.get("max_duration_minutes")
        return cls(
            underlying=optional_stored_text(d.get("underlying")),
            contract_subtype=optional_stored_text(d.get("contract_subtype")),
            min_expiry_days_from_backtest_start=to_int(
                d.get("min_expiry_days_from_backtest_start", 0)
            ),
            max_contracts=to_int(raw_max) if raw_max is not None else None,
            min_duration_minutes=to_int(raw_min_dur) if raw_min_dur is not None else None,
            max_duration_minutes=to_int(raw_max_dur) if raw_max_dur is not None else None,
        )


def apply_filter(
    specs: List[PredictionContractSpec],
    filt: PredictionUniverseFilter,
    backtest_start: datetime,
    backtest_end: Optional[datetime] = None,
    *,
    enforce_max_contracts: bool = True,
) -> List[PredictionContractSpec]:
    """Filter, sort by expiry ascending, and optionally cap the result.

    Args:
        specs: Candidate specs (e.g. from ``HistoricalSpecCatalog.load_all``).
        filt: Filter to apply.
        backtest_start: Anchor for the min-expiry-days check.
        backtest_end: Optional upper bound. When provided, specs whose
            ``market_start`` is at or after ``backtest_end`` are excluded
            (contract life is half-open ``[market_start, expiry)`` and the
            window is ``[start, end)``, so ``market_start == end`` has zero
            overlap — they could never have been active during the window).
        enforce_max_contracts: Whether to apply ``filt.max_contracts``. Live
            and paper resolution use the cap to limit the current active strip.
            Historical backtests can disable it so the full overlapping window
            is replayed instead of only the earliest N expiries.
    """
    matched = [s for s in specs if filt.matches(s, backtest_start)]
    if backtest_end is not None:
        matched = [s for s in matched if s.market_start < backtest_end]
    matched.sort(key=lambda s: s.expiry)
    if enforce_max_contracts and filt.max_contracts is not None:
        matched = matched[: filt.max_contracts]
    return matched


def select_current_and_next_direction_specs(
    specs: List[PredictionContractSpec],
    filt: PredictionUniverseFilter,
    now: datetime,
) -> List[PredictionContractSpec]:
    """Return the current/successor question-window strip."""
    candidates = apply_filter(specs, filt, now, enforce_max_contracts=False)
    candidates = sorted(
        {spec.instrument_id: spec for spec in candidates}.values(),
        key=lambda spec: (spec.expiry, spec.instrument_id),
    )
    for spec in candidates:
        if spec.contract_subtype != PredictionContractSubtype.DIRECTION:
            raise ValueError(
                f"Rolling direction universe received non-direction contract {spec.instrument_id!r}"
            )
        if spec.duration_minutes is None or spec.duration_minutes <= 0:
            raise ValueError(
                f"Rolling direction contract {spec.instrument_id!r} has invalid duration_minutes"
            )

    def _window_start(spec: PredictionContractSpec) -> datetime:
        assert spec.duration_minutes is not None
        return direction_window_start(spec.expiry, spec.duration_minutes)

    current = [spec for spec in candidates if _window_start(spec) <= now < spec.expiry]
    if not current:
        raise NoCurrentDirectionContractError(
            "Rolling direction universe requires exactly one current contract, found 0"
        )
    if len(current) != 1:
        raise ValueError(
            "Rolling direction universe requires exactly one current contract, found "
            f"{len(current)}"
        )
    current_spec = current[0]
    assert current_spec.duration_minutes is not None
    expected_expiry = current_spec.expiry + timedelta(minutes=current_spec.duration_minutes)
    successors = [spec for spec in candidates if spec.expiry == expected_expiry]
    if len(successors) != 1:
        raise ValueError("Rolling direction universe is missing its immediate successor")
    next_spec = successors[0]
    if (
        next_spec.duration_minutes != current_spec.duration_minutes
        or _window_start(next_spec) != current_spec.expiry
    ):
        raise ValueError("Rolling direction universe successor cadence is not contiguous")
    if current_spec.yes_token_id == next_spec.yes_token_id:
        raise ValueError("Rolling direction current and successor share a YES token")
    return [current_spec, next_spec]
