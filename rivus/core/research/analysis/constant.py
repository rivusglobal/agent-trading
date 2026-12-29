"""Constants for the analysis package and its alpha-pool coverage caller."""

from __future__ import annotations

from decimal import Decimal
from enum import Enum, StrEnum
from typing import Final

MS_PER_SECOND: Final[float] = 1000.0

# The pairwise |corr| at or above which an alpha is redundant against a pool member when the
# owner names no cap.
DEFAULT_POOL_CORRELATION_CAP: Final[float] = 0.75

# ``outcome_metrics`` block schema version. Bump on any change to the
# stored sufficient statistics or their meaning; readers refuse other versions.
POSITION_OUTCOME_METRICS_VERSION: Final[int] = 1
OUTCOME_METRICS_SUMMARY_KEY: Final[str] = "outcome_metrics"

# Per-side / worst-trade breakdown stored in the backtest summary (bounded, see
# rivus/core/research/analysis/trade/breakdown.py). Bump the version on any change to the block.
TRADE_BREAKDOWN_SUMMARY_KEY: Final[str] = "trade_breakdown"
TRADE_BREAKDOWN_VERSION: Final[int] = 1
#: At most this many worst (losing) position lifecycles are stored: the block never grows with
#: the number of trades.
TRADE_BREAKDOWN_WORST_COUNT: Final[int] = 10
#: How many of the stored worst trades the strategy researcher's prompt names.
TRADE_BREAKDOWN_RENDERED_WORST: Final[int] = 3
#: Instrument ids are cut to this many characters so the stored block has a fixed byte ceiling.
TRADE_BREAKDOWN_MAX_INSTRUMENT_CHARS: Final[int] = 80
#: Fractions of initial capital are stored as strings rounded to this many decimal places.
TRADE_BREAKDOWN_FRACTION_PLACES: Final[int] = 10


# Exit-reason breakdown of closing fills (rivus/core/research/analysis/exit_breakdown.py):
# count + net P&L per exit type and the stop trigger-to-fill gap, as summable sufficient
# statistics. Bump the version on any change to the block.
EXIT_BREAKDOWN_SUMMARY_KEY: Final[str] = "exit_breakdown"
# Per-alpha compute time of an inline alpha blend: one row per alpha (bars, total/max/mean seconds).
INLINE_ALPHA_TIMINGS_SUMMARY_KEY: Final[str] = "inline_alpha_timings"
EXIT_BREAKDOWN_VERSION: Final[int] = 1
# Stored on the summary / batch parent: the StopFillModel value the run used.
STOP_FILL_MODEL_SUMMARY_KEY: Final[str] = "stop_fill_model"
# Stored on the summary only when the run used a non-default FillVolumeBasis.
FILL_VOLUME_BASIS_SUMMARY_KEY: Final[str] = "fill_volume_basis"
# Stored on the summary only when the run used a non-default LimitFillPolicy.
LIMIT_FILL_POLICY_SUMMARY_KEY: Final[str] = "limit_fill_policy"
# Maker vs taker fill count / notional / fee breakdown block key.
MAKER_TAKER_SUMMARY_KEY: Final[str] = "maker_taker_summary"
# Post-fill 1m / 3m / 5m markout diagnostics block key.
MARKOUT_DIAGNOSTICS_SUMMARY_KEY: Final[str] = "markout_diagnostics"
# Tier-1 streaming simulated fill-integrity audit block key.
FILL_INTEGRITY_AUDIT_SUMMARY_KEY: Final[str] = "fill_integrity_audit"
# Tier-2 statistical plausibility flags block key (present when any plausibility check triggers).
PLAUSIBILITY_FLAGS_SUMMARY_KEY: Final[str] = "plausibility_flags"
# Stored on every backtest summary: the PartialRemainderPolicy value the run used. A summary
# without it predates the policy and was recorded under DROP.
PARTIAL_REMAINDER_POLICY_SUMMARY_KEY: Final[str] = "partial_remainder_policy"
# Stored on every backtest summary: the OrderSizingMark value the run used. A summary without it
# predates the setting and was sized under FILL_PRICE.
ORDER_SIZING_MARK_SUMMARY_KEY: Final[str] = "order_sizing_mark"
# Stored on every backtest summary and engine checkpoint: which fill rules the run used. A result
# without it ran rules 1. Bump it whenever the same run would fill differently. Rules 2: a buy is
# cut to the cash there is, a strategy sees its fills before it decides, stop and trailing-stop
# prices only use what the market had shown by then, and orders size from the bar close. Rules 3:
# LIVE_FILL_TIMEOUT entry MARKET orders also carry an event-time expires_at deadline
# (created_at + ttl_bars * bar_seconds) so sparse-tape entries expire on event time even with
# zero elapsed bars; exits are never time-expired.
FILL_RULES_SUMMARY_KEY: Final[str] = "fill_rules"
FILL_RULES: Final[int] = 3
# Stored on every single-job summary that decided a bar: the close instants of the first and last
# decided bar, warmup excluded (a daily bar dated D closes at D+1 00:00), and the window rule.
DECIDED_WINDOW_SUMMARY_KEY: Final[str] = "decided_window"
DECIDED_WINDOW_RULE: Final[str] = (
    "A bar is decided at its close. Exchange bars are replayed when start_date <= close < "
    "end_date (00:00 UTC); prediction-market trade bars also when close == end_date. A daily "
    "exchange bar dated D closes at D+1 00:00, so deciding D needs end_date D+2 or later."
)
# Stored on every backtest summary: the resolved participation rate / thin flat bar threshold
# and what they did to the fills (``FillModelling.to_block``); batch parents require the
# settings to agree across windows and sum the two counts.
FILL_MODELLING_SUMMARY_KEY: Final[str] = "fill_modelling"
# Stored on every summary: scoreboard units (a game or a whole day) the NBA universe
# window left out, as {unit_kind, et_date, id, reason} rows, and their count.
SKIPPED_UNITS_SUMMARY_KEY: Final[str] = "skipped_units"
SKIPPED_UNIT_COUNT_SUMMARY_KEY: Final[str] = "skipped_unit_count"
# Stored on every P&L summary: how many traded markets ran on a venue-close life (life end taken
# from the venue ``closedTime``, not Gamma's ``endDate``), carried flat after their last real bar
# (``ContractLifeFidelity.to_block``). A label; it never gates a result.
CONTRACT_LIFE_FIDELITY_SUMMARY_KEY: Final[str] = "contract_life_fidelity"
CONTRACT_LIFE_FIDELITY_MAX_ROWS: Final[int] = 50
# An independent-batch parent does not merge the block above (each child's result carries its
# own), so it stamps this scope: a missing block there never reads as "no extended life".
CONTRACT_LIFE_FIDELITY_SCOPE_RESULT_KEY: Final[str] = "contract_life_fidelity_scope"
CONTRACT_LIFE_FIDELITY_SCOPE_CHILD_RESULTS: Final[str] = "see_child_results"
SECONDS_PER_DAY: Final[int] = 86_400
# Failed venue-resolution store reads in the run (standing order 13); 0 = none failed.
RESOLUTION_STORE_READ_FAILURE_COUNT_SUMMARY_KEY: Final[str] = "resolution_store_read_failure_count"
# Scope of that count when it is not a whole-run total: the count is then null (unknown), never 0.
RESOLUTION_STORE_READ_FAILURE_SCOPE_SUMMARY_KEY: Final[str] = "resolution_store_read_failure_scope"
# A checkpoint-restored segment: earlier segments' failures were not carried.
RESOLUTION_STORE_READ_FAILURE_SCOPE_SEGMENT: Final[str] = "checkpoint_segment_only"
# A batch parent with at least one child whose count is unknown (partial or not recorded).
RESOLUTION_STORE_READ_FAILURE_SCOPE_INCOMPLETE: Final[str] = "incomplete_children"
# Stored on every P&L summary: each limit the run clamped (``ConstraintAdjustment.to_dict`` rows,
# aggregated per constraint; empty == nothing clamped), whether orders were admitted against
# PreTradeLimits, and the effective limits (``PreTradeLimits.to_dict``, or null).
CONSTRAINT_ADJUSTMENTS_SUMMARY_KEY: Final[str] = "constraint_adjustments"
LIMITS_ENFORCED_SUMMARY_KEY: Final[str] = "limits_enforced"
# The parameter set the run's strategy was built with
# (``rivus.application.strategies.resolved_params_adapter``).
RESOLVED_PARAMS_SUMMARY_KEY: Final[str] = "resolved_params"
LIMITS_SUMMARY_KEY: Final[str] = "limits"
# An independent-batch parent stamps this instead of the three keys above: it does not aggregate
# them across windows (each child's own result carries its values), so their absence on the parent
# reads "not aggregated", never "not recorded" or limits_enforced=False.
LIMITS_SCOPE_RESULT_KEY: Final[str] = "limits_scope"
LIMITS_SCOPE_NOT_AGGREGATED: Final[str] = "not_aggregated"
# Stored on every summary: the ``VenueFeeSchedule`` rows the run priced from. Owned here
# so report_writer stamps it from a constant;
# ``rivus.application.strategies.spec.constant.FEE_SCHEDULES_RESULT_KEY`` is this same object.
FEE_SCHEDULES_ASSUMED_SUMMARY_KEY: Final[str] = "fee_schedules_assumed"
# Stored on every P&L summary: position lifecycles left out of ``outcome_metrics`` (standing order
# 13).
N_POSITIONS_SKIPPED_SUMMARY_KEY: Final[str] = "n_positions_skipped"
# Net P&L of those left-out positions and how many were winners (net P&L > 0), so
# ``outcome_metrics`` + these reconcile to the run's total P&L and a skip cannot hide a loser.
SKIPPED_NET_PNL_SUMMARY_KEY: Final[str] = "skipped_net_pnl"
# A result that skipped positions says so, and says when the skips crossed the failure limit
# (the result is still persisted; the job then fails).
PARTIAL_POSITIONS_LABEL_SUMMARY_KEY: Final[str] = "partial_positions_label"
POSITION_SKIP_FAILURE_SUMMARY_KEY: Final[str] = "position_skip_failure"
SKIPPED_PNL_HITS_SUMMARY_KEY: Final[str] = "skipped_pnl_hits"
# Stop legs with no usable trigger, which ``exit_breakdown`` counts under "other".
UNPRICED_STOP_LEGS_SUMMARY_KEY: Final[str] = "unpriced_stop_legs"
# A Polymarket (prediction-universe) result states that its P&L is an upper bound: the simulated
# fill charges a constant 5 bps and lets an order take the whole bar, against a taker cost of at
# least half a 0.01 tick (about 100 bps at p=0.5), so fills are about 20x optimistic.
PNL_FILL_UPPER_BOUND_SUMMARY_KEY: Final[str] = "pnl_fill_upper_bound_label"
PNL_FILL_UPPER_BOUND_LABEL: Final[str] = (
    "PnL is an upper bound until the prediction-market fill fix: simulated fills are about 20x "
    "optimistic at p=0.5 (constant 5 bps slippage, no spread or size term)"
)
# Stored on every summary: how the run's MARKET and LIMIT orders ended
# (rivus/core/trading/engine/order/lifecycle_counts.py); batch parents sum their children's.
ORDER_LIFECYCLE_SUMMARY_KEY: Final[str] = "order_lifecycle"
UNRESOLVED_POSITIONS_SUMMARY_KEY: Final[str] = "unresolved_positions"
PNL_EXCLUDING_UNRESOLVED_SUMMARY_KEY: Final[str] = "total_pnl_excluding_unresolved"
EXIT_BREAKDOWN_BPS_PER_UNIT: Final[int] = 10_000


class PositionSkipCause(StrEnum):
    """Why one position lifecycle is left out of the outcome metrics (standing order 13).

    The value is the FIXED reason stored on the skipped-unit row, never exception text.
    """

    ENTRY_PRICE_OUTSIDE_DOMAIN = "entry price outside the open price domain"
    NON_POSITIVE_QUANTITY = "position quantity is not positive"


class ExitLegSkipCause(StrEnum):
    """Why one closing leg is left out of the exit breakdown (standing order 13).

    Never exception text.
    """

    STOP_WITHOUT_TRIGGER = "stop leg without a positive trigger price"


#: ``status`` of a diagnostic block that errored (``diagnostic_failed.DiagnosticFailed``).
DIAGNOSTIC_FAILED_STATUS: Final[str] = "failed"


class DiagnosticFailureReason(StrEnum):
    """Why a secondary diagnostic block is a failed marker. Fixed values, never exception text."""

    INVALID_BLOCK_INPUT = "invalid_block_input"
    #: Batch parent only: a window's block was itself a failed marker.
    CHILD_BLOCK_FAILED = "child_block_failed"


class UnavailableReason(str, Enum):
    """Why a derived position-outcome ratio cannot be computed."""

    NO_POSITIONS = "no_positions"
    NO_DEPLOYED_CAPITAL = "no_deployed_capital"
    NO_WINNERS = "no_winners"
    NO_LOSERS = "no_losers"
    # Batch parent only: child blocks disagree on capital base / backed-price rule,
    # or a child carries a metrics_version this reader does not understand.
    INCONSISTENT_CHILD_BLOCKS = "inconsistent_child_blocks"
    # The block errored when the run was reported (``diagnostic_failed.DiagnosticFailed``).
    BLOCK_FAILED = "block_failed"


class BackedPriceRule(str, Enum):
    """How the price paid for held exposure is derived."""

    DOMAIN_COMPLEMENT_FOR_SHORTS = "domain_complement_for_shorts"
    ENTRY_PRICE = "entry_price"


# Read-ahead of the buffered file over a ranged blob read: coalesces the parquet footer reads;
# a column chunk larger than this bypasses the buffer and is one ranged GET.
RANGE_READ_BUFFER_BYTES: Final[int] = 1 << 20
# Rows of one column decoded at a time when a coverage check streams a score parquet, and the
# buffered-stream size pyarrow reads a column chunk through (each refill is one ranged GET), so
# neither depends on the file's row-group height.
COVERAGE_BATCH_ROWS: Final[int] = 1 << 16
PARQUET_COLUMN_BUFFER_BYTES: Final[int] = 2 << 20
# Cells (rows x columns) one row group of a chunk-written signal parquet holds, so the footer
# does not grow by one column-chunk record per instrument per chunk.
SIGNAL_ROW_GROUP_CELLS: Final[int] = 1 << 20


BYTES_PER_MIB: Final[int] = 1024 * 1024
#: Rows of a pair of frames processed at once by the pair-correlation measures, so their
#: temporaries are a fixed chunk and not a multiple of the frame.
PAIR_CORRELATION_CHUNK_ROWS: Final[int] = 256

#: Quantity below which a position counts as flat: the Decimal dust a piecewise close can leave.
FLAT_QUANTITY_EPSILON: Final[Decimal] = Decimal("1e-9")

#: The number of the calculation rules a signal's scores are made with. Raise it by one in the
#: change that corrects a calculation, and add the fault to ``CALCULATION_FAULTS``.
CALCULATION_RULES: Final[int] = 2
