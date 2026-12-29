"""PortfolioConstructor — the forecast-to-book seam.

Weights are ``Decimal`` throughout because they map to money downstream.

1. Each leg's base absolute weight is ``base = (G / k)`` quantized DOWN
   (``ROUND_DOWN``) to :data:`WEIGHT_QUANTUM` (28 decimal places — Decimal's
   default context precision, far finer than any position sizing needs).
2. The first ``k - 1`` legs each get ``base``.
3. The final leg absorbs the residual ``G - base * (k - 1)`` so the absolute
   weights sum to ``G`` *exactly* (bit-for-bit Decimal equality), with no
   rounding drift. Because ``base`` is ``G / k`` rounded down, the residual is
   ``>= base`` and never negative — every leg stays non-zero and same-signed.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from decimal import ROUND_DOWN, Decimal, localcontext
from typing import Protocol, runtime_checkable

from rivus.core.contracts.errors import CandidateContractTypeError, CandidateContractViolationError
from rivus.core.contracts.portfolio import Portfolio
from rivus.core.contracts.target_weight_domain import STRUCTURAL_TARGET_WEIGHT_DOMAIN
from rivus.core.strategies.pipeline.constant import OUT_OF_RANGE_WEIGHT_PRECISION
from rivus.core.strategies.pipeline.constraint_resolver import (
    AdjustmentLayer,
    AdjustmentSeverity,
    BookHold,
    ConstraintAdjustment,
    PortfolioLimitsInput,
    fit_legs_to_universe,
    leg_count_adjustment,
    merge_adjustments,
    resolve_portfolio,
    weight_unit_adjustment,
)
from rivus.core.strategies.pipeline.return_forecast import ReturnForecast
from rivus.core.strategies.pipeline.side import Side
from rivus.core.strategies.pipeline.trading_intent import TradingIntent

# 28 significant places = Decimal's default context precision. Weights never need
# more resolution than this; quantizing here makes the residual assignment exact.
WEIGHT_QUANTUM = Decimal(10) ** -28

_LONG_REASON = "topn_long"
_SHORT_REASON = "topn_short"
_SCORE_PROPORTIONAL_LONG_REASON = "score_proportional_long"
_SCORE_PROPORTIONAL_SHORT_REASON = "score_proportional_short"
_CLOSER_REASON = "closed: dropped from selection"


def _side_for(weight: Decimal) -> Side:
    """The :class:`Side` whose sign convention ``weight`` satisfies."""
    if weight > 0:
        return Side.LONG
    if weight < 0:
        return Side.SHORT
    return Side.FLAT


def _project_onto_structural_weight_domain(weight: Decimal) -> Decimal:
    """Project ``weight`` onto the closed ``|w| <= 1`` admission interval.

    Used by the turnover-cap path when a drifted current weight sits outside
    the structural domain: the interpolant ``current + scale * (target -
    current)`` can land at e.g. ``1.015`` even though the uncapped target is
    admissible. Emitting that weight crashes the backtest at
    ``TradingEngine._intents_to_signals`` (validate-or-raise, never a
    transform). Projection is preferred over raising: current weights outside
    ``[-1, 1]`` are a mark-to-market fact after equity drawdowns, not a
    constructor configuration error, and a tight ``turnover_cap`` must still
    be able to walk the book back into the domain.
    """
    bound = STRUCTURAL_TARGET_WEIGHT_DOMAIN.max_abs_weight
    if weight > bound:
        return bound
    if weight < -bound:
        return -bound
    return weight


def select_ranked_legs(
    scores: Mapping[str, float], n_long: int, n_short: int
) -> tuple[list[str], list[str]]:
    """Top ``n_long`` / bottom ``n_short`` by score, ties by instrument id.

    When every score is equal and the instrument id would decide either who gets a place
    (``len(scores) > n_long + n_short``) or which side an instrument lands on
    (``n_long > 0 and n_short > 0``), returns ``([], [])`` so the book stays flat — matching
    the research preview. A single-sided book that takes every scored instrument keeps them
    all because the name decides nothing.
    """
    ranked = sorted(scores, key=lambda i: (-scores[i], i))
    if not ranked:
        return [], []
    if scores[ranked[0]] == scores[ranked[-1]] and (
        (n_long > 0 and n_short > 0) or len(ranked) > n_long + n_short
    ):
        return [], []
    return ranked[:n_long], (ranked[len(ranked) - n_short :] if n_short else [])


def _complete_book(intents: list[TradingIntent], portfolio: Portfolio) -> list[TradingIntent]:
    """Append a FLAT/zero-weight intent for every held instrument not already targeted.

    The complete-book invariant: every instrument with a non-zero
    position OR a non-zero target appears exactly once in the returned list. A
    constructor that emits intents only for the instruments it currently selects
    leaves a dropped instrument's position open forever — the engine has no
    "flatten what this bar's signals didn't mention" path — so gross exposure
    ratchets up without bound as the ranking churns.
    """
    targeted = {intent.instrument_id for intent in intents}
    closers = [
        TradingIntent(
            instrument_id=instrument_id,
            side=Side.FLAT,
            target_weight=Decimal("0"),
            reason=_CLOSER_REASON,
        )
        for instrument_id, position in portfolio.positions.items()
        if instrument_id not in targeted and not position.is_flat
    ]
    return intents + closers


@runtime_checkable
class PortfolioConstructor(Protocol):
    """Maps a return forecast to a target book of trading intents."""

    def build(self, forecasts: ReturnForecast, portfolio: Portfolio) -> list[TradingIntent]:
        """Return the target :class:`TradingIntent` list for ``forecasts``."""
        ...


@dataclass(eq=False, repr=False)
class TopNConstructor:
    """Long the top ``n_long`` forecasts, short the bottom ``n_short``, equal weight.

    Limit breaches in the arguments (``net_exposure`` beyond what the legs allow,
    a per-leg weight above ``max_weight``) are clamped by
    :func:`~rivus.core.strategies.pipeline.constraint_resolver.resolve_portfolio` and
    reported on :attr:`constraint_adjustments`; only integrity problems raise.

    Parameters
    ----------
    n_long:
        Number of highest-forecast instruments to go long. Must be ``>= 0``.
    n_short:
        Number of lowest-forecast instruments to go short. Must be ``>= 0``.
    gross_exposure:
        Total absolute weight across all legs. The absolute values of the
        produced intents' weights sum to exactly this ``Decimal``. Must be
        positive.
    max_weight:
        Optional per-leg weight cap (fraction of gross, e.g. ``0.10``). Each
        leg's weight is fixed at construction — ``gross_exposure /
        (n_long + n_short)`` when ``net_exposure`` is ``None``, or the heavier
        of the two ``net_exposure``-skewed per-side weights otherwise (see
        ``net_exposure`` below) — so this is validated ONCE here, at
        construction, rather than checked per rebalance. ``None`` means no cap
        (default).
    net_exposure:
        Optional target net exposure across the book, a signed fraction of
        capital (e.g. ``0.2`` for 20% net long, ``-0.1`` for 10% net short).
        Achieved by splitting ``gross_exposure`` unequally between the two
        sides — ``(gross_exposure + net_exposure) / 2`` spread equally across
        the ``n_long`` legs, ``(gross_exposure - net_exposure) / 2`` spread
        equally across the ``n_short`` legs, each side using the same
        exact-residual rounding rule as the unsplit case. ``None`` (default)
        reproduces today's single-group equal split exactly — net exposure is
        whatever falls out of ``n_long``/``n_short``/``gross_exposure`` — so an
        unset render stays byte-identical. ``abs(net_exposure)`` must not
        exceed ``gross_exposure`` (unachievable with any split); ``n_short ==
        0`` (long-only) requires ``net_exposure in (None, gross_exposure)``,
        and ``n_long == 0`` (short-only) requires ``net_exposure in (None,
        -gross_exposure)``.
    turnover_cap:
        Optional ceiling on per-rebalance turnover, as a FRACTION of
        ``gross_exposure``: the sum of ``|target - current|`` across the
        complete book may not exceed ``turnover_cap * gross_exposure``. When it
        would, every leg moves the same fraction of the way from its current
        weight toward its target. ``None`` (default) means unbounded — the book
        is exactly the uncapped construction.
    """

    n_long: int
    n_short: int
    gross_exposure: Decimal
    max_weight: Decimal | None = None
    net_exposure: Decimal | None = None
    turnover_cap: Decimal | None = None

    def __post_init__(self) -> None:
        for name, value in (
            ("gross_exposure", self.gross_exposure),
            ("net_exposure", self.net_exposure),
            ("max_weight", self.max_weight),
            ("turnover_cap", self.turnover_cap),
        ):
            if value is not None and not isinstance(value, Decimal):
                raise CandidateContractTypeError(
                    f"{name} must be Decimal, got {type(value).__name__}"
                )
        resolved = resolve_portfolio(
            PortfolioLimitsInput(
                n_long=self.n_long,
                n_short=self.n_short,
                gross_exposure=self.gross_exposure,
                net_exposure=self.net_exposure,
                max_weight=self.max_weight,
                turnover_cap=self.turnover_cap,
            ),
            AdjustmentLayer.CONSTRUCTOR,
        )
        # Clamped limit breaches are applied, never raised, and stay visible.
        self._adjustments: dict[tuple[str, str], ConstraintAdjustment] = {}
        for adjustment in resolved.adjustments:
            merge_adjustments(self._adjustments, adjustment)
        self._n_long = self.n_long
        self._n_short = self.n_short
        self._gross_exposure = resolved.gross_exposure
        self._net_exposure = resolved.net_exposure
        self._turnover_cap = self.turnover_cap
        self._max_weight = self.max_weight
        self._hold = BookHold()

    @property
    def constraint_adjustments(self) -> tuple[ConstraintAdjustment, ...]:
        """Every limit this constructor clamped (init-time and per-rebalance, aggregated)."""
        return tuple(self._adjustments.values())

    @property
    def required_instruments(self) -> int:
        """Both legs, filled without overlap (:class:`InstrumentMinimumDeclaring`)."""
        return self._n_long + self._n_short

    def build(self, forecasts: ReturnForecast, portfolio: Portfolio) -> list[TradingIntent]:
        """Return LONG/SHORT intents for the top/bottom forecasts.

        Ranked by expected return descending, ties by ``instrument_id`` ascending; the rounding
        residual lands on the last selected leg.
        A forecast covering fewer than ``n_long + n_short`` shrinks both legs in proportion
        (``CLAMP_LEG_COUNT``); one that cannot carry the book's shape holds the last book
        (``HOLD_LAST_BOOK``) for up to ``HOLD_LIMIT`` bars, then ``ConstraintError``.
        """
        expected = forecasts.expected_returns
        n_long, n_short = self._n_long, self._n_short
        gross, net = self._gross_exposure, self._net_exposure
        if len(expected) < n_long + n_short:
            fit = fit_legs_to_universe(n_long, n_short, len(expected))
            if fit is None:
                return self._hold.hold(
                    self._adjustments,
                    constraint="portfolio.n_long + portfolio.n_short",
                    reason=f"forecast covers only {len(expected)} instruments, too few for "
                    f"n_long={n_long}, n_short={n_short}",
                    fix="widen the universe or lower n_long / n_short",
                )
            merge_adjustments(
                self._adjustments,
                leg_count_adjustment(
                    (n_long, n_short), fit, len(expected), AdjustmentLayer.CONSTRUCTOR
                ),
            )
            n_long, n_short = fit
            resolved = resolve_portfolio(
                PortfolioLimitsInput(
                    n_long=n_long,
                    n_short=n_short,
                    gross_exposure=gross,
                    net_exposure=net,
                    max_weight=self._max_weight,
                ),
                AdjustmentLayer.CONSTRUCTOR,
            )
            for adjustment in resolved.adjustments:
                merge_adjustments(self._adjustments, adjustment)
            gross, net = resolved.gross_exposure, resolved.net_exposure

        longs, shorts = select_ranked_legs(expected, n_long, n_short)

        # (instrument, side) in the stable order the residual rule depends on:
        # longs first (highest forecast first), then shorts (lowest forecast last).
        legs: list[tuple[str, Side]] = [(inst, Side.LONG) for inst in longs]
        legs += [(inst, Side.SHORT) for inst in shorts]

        intents: list[TradingIntent] = []
        if legs:
            if net is None:
                abs_weights = self._equal_abs_weights(len(legs), gross)
            else:
                long_budget = (gross + net) / 2
                short_budget = (gross - net) / 2
                long_weights = self._equal_abs_weights(len(longs), long_budget) if longs else []
                short_weights = self._equal_abs_weights(len(shorts), short_budget) if shorts else []
                abs_weights = long_weights + short_weights

            for (instrument_id, side), abs_weight in zip(legs, abs_weights, strict=False):
                signed = abs_weight if side is Side.LONG else -abs_weight
                reason = _LONG_REASON if side is Side.LONG else _SHORT_REASON
                intents.append(
                    TradingIntent(
                        instrument_id=instrument_id,
                        side=side,
                        target_weight=signed,
                        reason=reason,
                    )
                )
        book = _complete_book(self._project_to_unit(intents), portfolio)
        if self._turnover_cap is not None:
            book = self._apply_turnover_cap(book, portfolio, self._turnover_cap)
        self._hold.ok(book)
        return book

    def _project_to_unit(self, intents: list[TradingIntent]) -> list[TradingIntent]:
        """Clamp any target beyond |w| <= 1 onto the bound, one reported row per bar."""
        out: list[TradingIntent] = []
        for intent in intents:
            weight = _project_onto_structural_weight_domain(intent.target_weight)
            if weight != intent.target_weight:
                merge_adjustments(
                    self._adjustments,
                    weight_unit_adjustment(
                        intent.target_weight, weight, AdjustmentLayer.CONSTRUCTOR
                    ),
                )
                intent = TradingIntent(
                    instrument_id=intent.instrument_id,
                    side=intent.side,
                    target_weight=weight,
                    reason=intent.reason,
                )
            out.append(intent)
        return out

    def _apply_turnover_cap(
        self, book: list[TradingIntent], portfolio: Portfolio, cap: Decimal
    ) -> list[TradingIntent]:
        """Scale every leg's move toward its target so aggregate turnover fits the cap.

        Each capped weight is then projected onto the structural target-weight
        domain. Current weights are
        ``Portfolio.position_weights`` and can exceed ``1`` after adverse equity moves; a tight
        ``turnover_cap`` interpolant then lands outside ``|w| <= 1`` even when
        every uncapped target is admissible. Domain projection takes precedence
        over exact turnover arithmetic in that case — the engine's admission
        gate is validate-or-raise and must never see an out-of-domain intent.
        """
        equity = portfolio.total_equity
        if equity <= 0:
            raise ValueError(
                f"turnover_cap needs a positive total_equity to measure current weights, "
                f"got {equity}"
            )
        current = portfolio.position_weights()
        book = self._project_to_unit(book)
        deltas = [
            intent.target_weight - current.get(intent.instrument_id, Decimal("0"))
            for intent in book
        ]
        naive_turnover = sum((abs(delta) for delta in deltas), start=Decimal("0"))
        cap_abs = cap * self._gross_exposure
        if naive_turnover <= cap_abs:
            return book

        scale = cap_abs / naive_turnover
        merge_adjustments(
            self._adjustments,
            ConstraintAdjustment(
                code="CLAMP_TURNOVER",
                constraint="portfolio.turnover_cap",
                requested=str(naive_turnover / self._gross_exposure),
                applied=str(cap),
                reason=(
                    "rebalance turnover exceeded turnover_cap * gross_exposure; every leg moved "
                    f"{scale:.4f} of the way to its target"
                ),
                layer=AdjustmentLayer.CONSTRUCTOR,
                severity=AdjustmentSeverity.INFO,
            ),
        )
        capped: list[TradingIntent] = []
        for intent, delta in zip(book, deltas, strict=False):
            weight = _project_onto_structural_weight_domain(
                current.get(intent.instrument_id, Decimal("0")) + scale * delta
            )
            capped.append(
                TradingIntent(
                    instrument_id=intent.instrument_id,
                    side=_side_for(weight),
                    target_weight=weight,
                    reason=intent.reason,
                )
            )
        return capped

    def _equal_abs_weights(self, k: int, budget: Decimal) -> list[Decimal]:
        """Return ``k`` absolute weights summing exactly to ``budget``."""
        with localcontext() as ctx:
            # A weight >= 1 (gross too large for the legs) has more than 28 significant
            # digits once quantized to 28 places, so it needs a wider context for the
            # unit clamp to report it. Every in-range book keeps the exact
            # default-precision result (widening it would change the 28th place).
            if (budget / Decimal(k)).adjusted() >= 0:
                ctx.prec = OUT_OF_RANGE_WEIGHT_PRECISION
            return self._split(k, budget)

    @staticmethod
    def _split(k: int, budget: Decimal) -> list[Decimal]:
        base = (budget / Decimal(k)).quantize(WEIGHT_QUANTUM, rounding=ROUND_DOWN)
        head = [base] * (k - 1)
        residual = budget - base * (k - 1)
        return head + [residual]


class ScoreProportionalConstructor:
    """Size every instrument in proportion to its forecast magnitude.

    Preserves the sizing the deleted ``ml_score_strategy`` used, as an explicit
    chosen option rather than a behaviour lost with that module:
    ``weight[i] = normalized_score[i] * (max_gross / N)`` over the ``N``
    instruments the forecast covers. Positive forecasts go LONG, negative go
    SHORT, and a zero forecast produces no intent — an instrument the model has
    no view on is not held.

    Scores are normalized cross-sectionally by the largest absolute forecast, so
    the most-confident instrument gets the full ``max_gross / N`` slice and the
    rest scale below it. That makes total gross exposure a CEILING, reached only
    when every instrument is maximally confident, rather than a constant.
    Contrast :class:`TopNConstructor`, which always deploys exactly
    ``gross_exposure`` across a fixed leg count.

    Parameters
    ----------
    max_gross:
        Ceiling on total absolute weight. Must be a positive ``Decimal``.
    """

    def __init__(self, max_gross: Decimal) -> None:
        if not isinstance(max_gross, Decimal):
            raise CandidateContractTypeError(
                f"max_gross must be Decimal, got {type(max_gross).__name__}"
            )
        if max_gross <= 0:
            raise CandidateContractViolationError(f"max_gross must be positive, got {max_gross}")
        self._max_gross = max_gross

    def build(self, forecasts: ReturnForecast, portfolio: Portfolio) -> list[TradingIntent]:
        """Return magnitude-proportional intents, one per non-zero forecast."""
        expected = forecasts.expected_returns
        if not expected:
            return _complete_book([], portfolio)
        peak = max(abs(Decimal(str(value))) for value in expected.values())
        if peak == 0:
            # A flat panel is a real, meaningful state: the model has no view on
            # anything. Hold nothing rather than dividing by zero or fabricating
            # an arbitrary equal-weight book. Existing positions are still
            # closed — "no view" means hold nothing, not freeze what we hold.
            return _complete_book([], portfolio)

        slice_weight = self._max_gross / Decimal(len(expected))
        intents: list[TradingIntent] = []
        for instrument_id in sorted(expected):
            value = Decimal(str(expected[instrument_id]))
            if value == 0:
                continue
            signed = (value / peak) * slice_weight
            intents.append(
                TradingIntent(
                    instrument_id=instrument_id,
                    side=Side.LONG if value > 0 else Side.SHORT,
                    target_weight=signed,
                    reason=(
                        _SCORE_PROPORTIONAL_LONG_REASON
                        if value > 0
                        else _SCORE_PROPORTIONAL_SHORT_REASON
                    ),
                )
            )
        return _complete_book(intents, portfolio)
