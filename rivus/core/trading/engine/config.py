"""Engine Configuration"""

import math
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import List, Mapping, Optional, Tuple, Union

from rivus.core.contracts.instrument_convention import VenueFamily
from rivus.core.contracts.untradable_span import UntradableSpan
from rivus.core.market_data.bar_stream.shared.bar_producer_constant import MAX_LOG_DETAIL_CHARS
from rivus.core.market_data.bar_stream.trade_print_screen import safe_log_text
from rivus.core.market_data.catalog.index_membership import MembershipSchedule
from rivus.core.trading.engine.constant import DEFAULT_FILL_TIMEOUT_SECONDS
from rivus.core.trading.engine.fee.model import FeeModelConfig
from rivus.core.trading.engine.fill.allowance import validate_participation_rate
from rivus.core.trading.engine.fill.modelling import (
    BPS_CEILING,
    normalize_fee_model_by_prefix,
    normalize_max_participation_rate_by_prefix,
    normalize_slippage_bps_by_prefix,
)
from rivus.core.trading.engine.fill.types import FillVolumeBasis, LimitFillPolicy
from rivus.core.trading.engine.market.price_domain import PriceDomain
from rivus.core.trading.engine.orders.stop_types import StopFillModel
from rivus.core.trading.engine.orders.types import OrderSizingMark, PartialRemainderPolicy
from rivus.core.trading.engine.orders.untradable_order_sweep import UntradableSweepPolicy
from rivus.core.trading.engine.risk.pre_trade_limits import (
    PreTradeLimits,
    default_pre_trade_limits,
)
from rivus.core.trading.engine.venue.order_rules import VenueOrderRules
from rivus.core.trading.recording.constant import DEFAULT_FLUSH_ROWS
from rivus.core.trading.recording.types import RecordingConfig, RecordingMode

# Supported bar frequencies: the single owner. rivus.core.infra.config.rivus_config re-imports it
# (this module cannot import config: config -> engine package -> engine_config).
# ``1s``/``5s``/``15s`` are included for sub-minute event-driven contracts; they are
# valid Frequency enum values so the bar pipeline + tiered loader resolve
# sub-minute files natively.
VALID_FREQUENCIES = ("1s", "5s", "15s", "60s", "1m", "5m", "15m", "30m", "1h", "2h", "6h", "1d")

# Supported execution policies. Mirrors the VALID_POLICIES tuple in
# rivus.application.trading.engines.execution_policy.ExecutionPolicyRouter, duplicated
# here to avoid importing a heavier module during config construction.
VALID_EXECUTION_POLICIES = ("market", "limit_at_touch", "twap", "limit_retreat")

# Supported pre-trade market-rule policies. "none" preserves the existing
# crypto-style behavior (T+0, fractional qty, no bands, shorting allowed);
# "a_share" enforces China A-share rules (T+1, 100-share buy lots, daily price
# bands, no shorting) on the simulated/paper path. This is orthogonal to
# ``execution_policy`` above (which controls price-improvement tactics), so it
# is a distinct field rather than a new ``execution_policy`` value.
VALID_MARKET_RULE_POLICIES = ("none", "a_share")

# Basis-point ceiling: single definition lives in fill/modelling.py.
_BPS_CEILING = BPS_CEILING

# ALPHA_SCORE/PROBABILITY signal sizing scales by ``max_position_pct`` of equity when a run sets
# it; unset (None) means scale 1.0. There is no fraction-of-equity default, and TARGET_WEIGHT is
# never scaled by it. Backtest, paper and live take the same RivusConfig value.

# Default starting capital for engine runs across backtest, paper, live, and
# risk-management modules.
DEFAULT_INITIAL_CAPITAL = Decimal("100000")

# Default minimum trade notional for the economic no-trade band gate
# (PositionBasis / economic band). A same-side rebalance whose order
# notional falls below this is economic noise (fee/price-drift residual from
# restating an already-committed target), not a real trade.
DEFAULT_MIN_TRADE_NOTIONAL = Decimal("1")

# Default rebalance band: a same-side rebalance whose |order_qty| is smaller
# than this fraction of |target_qty| is the same kind of noise.
DEFAULT_REBALANCE_BAND_PCT = Decimal("0.02")


@dataclass
class EngineConfig:
    """Configuration for TradingEngine."""

    initial_capital: Decimal = DEFAULT_INITIAL_CAPITAL
    # Optional recurring dollar contribution added to cash on the first non-warmup
    # trading day of each calendar month. None (default) keeps single-starting-capital
    # behavior unchanged.
    monthly_contribution: Optional[Decimal] = None
    primary_frequency: str = "1h"
    max_position_pct: Optional[Decimal] = None
    # Economic no-trade band gate (replaces the dimensionless MIN_ORDER_SIZE
    # floor). Applied only to same-side rebalances -- opens, closes, and
    # sign-flips always bypass the band and size at full delta.
    min_trade_notional: Decimal = DEFAULT_MIN_TRADE_NOTIONAL
    rebalance_band_pct: Decimal = DEFAULT_REBALANCE_BAND_PCT
    limit_order_ttl_bars: int = 1  # Match PineScript 15-min TTL on 15m bars
    # Event-time and bar-count horizon a MARKET order on LIVE_FILL_TIMEOUT families may stay
    # unfilled before its remainder is released; mirrors RivusConfig.fill_timeout_seconds (see
    # _market_order_ttl_bars and _market_order_ttl_duration).
    fill_timeout_seconds: float = DEFAULT_FILL_TIMEOUT_SECONDS
    snapshot_interval_bars: int = 60
    max_historical_bars: int = 200
    fees_bps: float = 5.0  # Taker/flat fee rate; 5bps conservative default
    # Maker (resting limit fill) fee rate. None means the venue has no
    # separate maker rate -- resolves to fees_bps (see resolved_maker_fees_bps).
    fees_maker_bps: Optional[float] = None
    # Optional pluggable fee model. None (default) keeps the flat-bps
    # path built from fees_bps/fees_maker_bps. When set, it takes precedence over
    # the bps fields in the SimulatedAdapter fee calculation.
    fee_model: Optional[FeeModelConfig] = None
    # Optional venue price-domain admission gate. None (default)
    # means unbounded -- today's existing behavior, unchanged. When set, an
    # order whose limit_price/stop_price falls outside the domain is rejected
    # at order admission (see TradingEngine._process_signal_with_reason)
    # instead of silently simulating a fill no real venue could produce.
    price_domain: Optional[PriceDomain] = None
    # Venue minimum order size + what to do with a position left below it.
    # Default models no minimum and alerts on any sub-minimum exit.
    venue_order_rules: VenueOrderRules = field(default_factory=VenueOrderRules)
    # Pre-trade admission limits on the exposure-increasing part of every order
    # (cash floor, gross leverage, per-instrument cost cap). Always on: the default is
    # ``default_pre_trade_limits()`` (1x gross, cash >= 0); there is no unbounded setting.
    limits: PreTradeLimits = field(default_factory=default_pre_trade_limits)
    slippage_bps: float = 5.0
    # Maximum share of a fill bar's traded volume that a single simulated fill
    # may consume. Deliberately NOT Optional: unlike max_position_pct
    # there is no "off". The hard `fill <= bar.volume` bound is unconditional,
    # and this knob can only TIGHTEN it — the default of 1 means "at most the
    # whole bar", which is exactly the hard bound.
    max_participation_rate: Decimal = Decimal("1")
    # How a triggered protective stop fills in simulation. LEGACY sends
    # a stop-limit priced stop_limit_slip_bps past the stop.
    stop_fill_model: StopFillModel = StopFillModel.LEGACY_STOP_LIMIT
    # Which share of the fill bar's volume the cap above applies to.
    # TOTAL keeps every recorded result byte-identical.
    fill_volume_basis: FillVolumeBasis = FillVolumeBasis.TOTAL
    # What reaches a simulated limit order: TOUCH a trade at the limit, STRICT_TOUCH_THROUGH only
    # one beyond it.
    # The fills of one bar share its volume under both.
    limit_fill_policy: LimitFillPolicy = LimitFillPolicy.TOUCH
    # What the simulated venue does with the unfilled remainder of a partially filled MARKET or
    # LIMIT order: DROP reproduces every recorded result, REST keeps it resting.
    partial_remainder_policy: PartialRemainderPolicy = PartialRemainderPolicy.DROP
    # Mark of a just-filled position when a backtest sizes the same bar's orders. BAR_CLOSE is
    # what paper and live always use; FILL_PRICE is the rule of backtests under fill rules 1.
    order_sizing_mark: OrderSizingMark = OrderSizingMark.BAR_CLOSE
    frequencies: List[str] = field(default_factory=lambda: ["1m", "5m", "15m", "1h"])
    # Pyramid limit: maximum number of same-direction entries per position.
    # Matches PineScript's `pyramiding` parameter. None = unlimited.
    # PineScript default: pyramiding=3 (initial entry counts as 1).
    max_pyramids: Optional[int] = None

    # Execution policy: how "market" intent is executed.
    # "market" = raw market order (current default), "limit_at_touch" = limit at
    # best bid/ask (chase-exhaustion aborts rather than crossing the spread —
    # see limit_timeout_bars/limit_chase_max_bars below), "twap" = split into
    # N child orders, "limit_retreat" = position-aware limit with directional
    # retreat.
    execution_policy: str = "market"

    # Bars an execution-policy limit is allowed to rest before the policy gives
    # up on price improvement. DISTINCT from ``limit_order_ttl_bars``, which is
    # the engine's own pending-order expiry: this knob is read only by the
    # execution-policy executors (execution_policy.py) and decides what happens
    # on an unfilled policy limit.
    #   0  -> abort on the SAME bar: cancel the resting limit, no market
    #         fallback (never crosses the spread — see execution_policy.py's
    #         _cancel_and_abort and fill_semantics.md).
    #   >0 -> keep the (GTC) intent alive so the next bar re-derives a fresh
    #         limit off that bar — i.e. a per-bar limit chase.
    # Default 1 (chase) is the value the system was previously pinned at by
    # ExecutionPolicyRouter.create's own default; changing it would flip every
    # existing non-market run.
    limit_timeout_bars: int = 1

    # Bounded per-bar limit chase, DISTINCT from both ``limit_timeout_bars``
    # (whose default of 1 already means "chase forever" and cannot be
    # repurposed without breaking every existing non-market config) and
    # ``limit_order_ttl_bars`` (the engine's PendingOrderQueue TTL for
    # explicit Signal-level LIMIT/STOP orders, unrelated to execution-policy
    # derived limits on MARKET intents). Read only by the execution-policy
    # executors (execution_policy.py):
    #   None -> unbounded chase (today's unchanged behavior).
    #   N    -> keep re-pricing at the latest bar for up to N unfilled
    #           attempts, then abort on attempt N+1: cancel the resting limit,
    #           no market fallback. N=0 is legal (abort on the very first
    #           attempt).
    # Orthogonal to limit_timeout_bars==0 (unconditional same-bar abort,
    # unaffected by this field). Neither exhaustion path ever escalates to a
    # genuine market fill — see execution_policy.py's _cancel_and_abort.
    limit_chase_max_bars: Optional[int] = None

    # Pre-trade market-rule policy: "none" (default, current behavior) or
    # "a_share" (China A-share T+1 / lot-size / price-band / no-short gate).
    # Enforced in TradingEngine before an order is queued.
    market_rule_policy: str = "none"

    # Per-date index membership of an index-universe backtest: a non-member is not rankable, gets
    # no new entry, and a held one is sold on its next tradable bar. None (default): no mask.
    universe_membership: Optional[MembershipSchedule] = None

    # Backtest spans where an instrument has no bars: not rankable, no order, no protective exit; a
    # held position keeps its last price, and a delisted one is closed at it. Empty: no mask.
    untradable_spans: Tuple[UntradableSpan, ...] = ()

    # RetreatingLimitExecutor parameters (only used when
    # execution_policy == "limit_retreat"):
    #   theo_std_bps: per-bar theoretical std in bps, scales aggressive retreat.
    #   max_position_usd: notional position size at which aggressive retreat
    #     reaches the full theo_std (saturation point). MUST be > 0.
    #   base_edge_bps: minimum half-spread in bps applied regardless of position.
    theo_std_bps: float = 10.0
    max_position_usd: Optional[float] = None
    base_edge_bps: float = 5.0

    # Protected diming parameters (only used when execution_policy == "limit_retreat"):
    #   diming_levels: number of ticks to improve limit price toward midpoint.
    #     0 (default) disables diming entirely — behavior identical to retreat-only.
    #   diming_protection_bps: minimum residual spread in bps after diming; if the
    #     spread after improvement is narrower than this, diming is suppressed and
    #     the retreat limit is used instead.
    #   tick_size: fractional tick as a proportion of bar close (must be > 0).
    #   spread_fraction: fraction of bar high-low range used as spread estimate (must be > 0).
    diming_levels: int = 0
    diming_protection_bps: float = 1.0
    tick_size: float = 0.0001
    spread_fraction: float = 0.1

    # Match PineScript's calc_on_order_fills=true: re-run strategy after
    # pending order fills so that newly entered positions receive trail
    # params on the SAME bar as entry (eliminates 1-bar delay).
    # Only TRAIL param updates are applied; exits are NOT evaluated
    # until the next bar (min 1-bar hold enforced).
    calc_on_order_fills: bool = True

    # Fill semantics: always next-bar (Bar T+1). RALPH_ITER_48 attempted to match
    # TV's process_orders_on_close by same-bar fill, but it used bar T's OHLC
    # (high/low) to fill limits ("did price touch limit during bar T?"), which
    # is not feasible at bar close (you only have close price). TV's setting
    # fills market orders at bar closing price (end-of-bar); we enforce Bar T+1
    # (fill at next bar open when limit condition is met), which is realistic.

    # Spec 003: When set, bars before this date are fed to the strategy for
    # indicator warmup but all signals are discarded (no orders placed).
    start_trading_date: Optional[datetime] = None

    # Timeline recording: when True, the engine records a BarSnapshot at each
    # bar for post-hoc analysis. If timeline_output_path is also set, the
    # timeline is automatically saved to Parquet on finalization.
    record_timeline: bool = False
    # Record the engine's own stops too, and publish them and the open orders with the timeline.
    record_order_tables: bool = False
    # Stateful continuation disables cumulative IC/signal history. Runtime
    # trading state remains exact while artifact memory stays bounded.
    record_signal_history: bool = True
    timeline_output_path: Optional[Path] = None
    # WHERE the recorded streams live. Orthogonal to the flags above,
    # which say WHAT to record: two questions, two fields. The default is
    # today's behavior -- everything held in memory for the run's lifetime --
    # so every construction site that wants bounded residency must opt into
    # SPILL explicitly. There is deliberately no "spill if a root happens to
    # exist" inference.
    recording: RecordingConfig = field(
        default_factory=lambda: RecordingConfig(
            mode=RecordingMode.IN_MEMORY, root=None, flush_rows=DEFAULT_FLUSH_ROWS
        )
    )

    # When True, skip order execution and portfolio tracking.
    # Only signal generation and IC evaluation run.
    # Use for execution-agnostic alpha autoresearch.
    evaluate_alpha_only: bool = False
    # Pending-order sweep (design: live-engine-execution, Open proposals). Empty = off; a family
    # is swept only when it names its own halt bound.
    untradable_sweep: Mapping[VenueFamily, UntradableSweepPolicy] = field(default_factory=dict)
    # Optional per-instrument-prefix fill overrides (keyed by ``instrument_id.split(":", 1)[0]``).
    # None (default) keeps every instrument on the global fee, slippage, and participation caps.
    fee_model_by_prefix: Optional[Mapping[str, FeeModelConfig]] = None
    slippage_bps_by_prefix: Optional[Mapping[str, float]] = None
    max_participation_rate_by_prefix: Optional[Mapping[str, Union[Decimal, float]]] = None

    def __post_init__(self) -> None:
        """
        Validate config parameters at construction time (RB-H007).

        Raises descriptive `ValueError`s immediately so configuration
        mistakes surface at startup, not mid-backtest.
        """
        # monthly_contribution: optional; when set, must be finite and strictly positive.
        if self.monthly_contribution is not None and (
            not self.monthly_contribution.is_finite() or self.monthly_contribution <= 0
        ):
            raise ValueError(
                f"monthly_contribution must be > 0 or None, got {self.monthly_contribution}"
            )
        # initial_capital: must be strictly positive unless recurring contributions fund the run,
        # in which case 0 starting capital is allowed (negative is always invalid).
        if self.monthly_contribution is not None:
            if not self.initial_capital.is_finite() or self.initial_capital < 0:
                raise ValueError(
                    f"initial_capital must be >= 0 with monthly_contribution, "
                    f"got {self.initial_capital}"
                )
        elif not self.initial_capital.is_finite() or self.initial_capital <= 0:
            raise ValueError(f"initial_capital must be > 0, got {self.initial_capital}")

        self._validate_frequencies()
        self._validate_costs()
        self._validate_order_handling()
        self._validate_market_making()

    def _validate_frequencies(self) -> None:
        # primary_frequency: non-empty and in the allowlist
        if not self.primary_frequency:
            raise ValueError("primary_frequency must be a non-empty string")
        if self.primary_frequency not in VALID_FREQUENCIES:
            raise ValueError(
                f"primary_frequency {safe_log_text(self.primary_frequency)} is not valid. "
                f"Valid frequencies: {VALID_FREQUENCIES}"
            )

        # frequencies: non-empty list, each item in the allowlist
        if not self.frequencies:
            raise ValueError("frequencies must be a non-empty list")
        for freq in self.frequencies:
            if freq not in VALID_FREQUENCIES:
                raise ValueError(
                    f"frequencies contains invalid entry {safe_log_text(freq)}. "
                    f"Valid frequencies: {VALID_FREQUENCIES}"
                )

        # primary_frequency must be present in frequencies (engine depends
        # on this — primary bars drive bar_t+1 fill logic).
        if self.primary_frequency not in self.frequencies:
            raise ValueError(
                f"primary_frequency {safe_log_text(self.primary_frequency)} must be included "
                f"in frequencies {safe_log_text(str(self.frequencies), MAX_LOG_DETAIL_CHARS)}"
            )

    def _validate_costs(self) -> None:
        # fees_bps / slippage_bps: 0 <= x < 10000 bps (non-negative and less
        # than 100%). Zero is allowed (some adapters intentionally disable
        # cost modeling).
        if not math.isfinite(self.fees_bps) or self.fees_bps < 0 or self.fees_bps >= _BPS_CEILING:
            raise ValueError(
                f"fees_bps must satisfy 0 <= fees_bps < {_BPS_CEILING}, got {self.fees_bps}"
            )
        if self.fees_maker_bps is not None and (
            not math.isfinite(self.fees_maker_bps)
            or self.fees_maker_bps < 0
            or self.fees_maker_bps >= _BPS_CEILING
        ):
            raise ValueError(
                f"fees_maker_bps must satisfy 0 <= fees_maker_bps < {_BPS_CEILING}, "
                f"got {self.fees_maker_bps}"
            )
        if (
            not math.isfinite(self.slippage_bps)
            or self.slippage_bps < 0
            or self.slippage_bps >= _BPS_CEILING
        ):
            raise ValueError(
                f"slippage_bps must satisfy 0 <= slippage_bps < {_BPS_CEILING}, "
                f"got {self.slippage_bps}"
            )

        # max_participation_rate: must be in (0, 1]. Single definition of the
        # rule lives in fill_allowance.py; do not restate the range here.
        validate_participation_rate(self.max_participation_rate)
        if self.fee_model_by_prefix is not None:
            self.fee_model_by_prefix = normalize_fee_model_by_prefix(self.fee_model_by_prefix)
        if self.slippage_bps_by_prefix is not None:
            self.slippage_bps_by_prefix = normalize_slippage_bps_by_prefix(
                self.slippage_bps_by_prefix
            )
        if self.max_participation_rate_by_prefix is not None:
            self.max_participation_rate_by_prefix = normalize_max_participation_rate_by_prefix(
                self.max_participation_rate_by_prefix
            )

        # max_position_pct: optional; if set, must be in (0, 1].
        if self.max_position_pct is not None:
            if self.max_position_pct <= 0 or self.max_position_pct > 1:
                raise ValueError(
                    f"max_position_pct must satisfy 0 < max_position_pct <= 1, "
                    f"got {self.max_position_pct}"
                )

    def _validate_order_handling(self) -> None:
        # Bar count fields: max_historical_bars and snapshot_interval_bars
        # must be strictly positive; limit_order_ttl_bars must be >= 0.
        if self.max_historical_bars <= 0:
            raise ValueError(f"max_historical_bars must be > 0, got {self.max_historical_bars}")
        if self.snapshot_interval_bars <= 0:
            raise ValueError(
                f"snapshot_interval_bars must be > 0, got {self.snapshot_interval_bars}"
            )
        if self.limit_order_ttl_bars < 0:
            raise ValueError(f"limit_order_ttl_bars must be >= 0, got {self.limit_order_ttl_bars}")
        # min_trade_notional: must be non-negative.
        if self.min_trade_notional < 0:
            raise ValueError(f"min_trade_notional must be >= 0, got {self.min_trade_notional}")
        # rebalance_band_pct: fraction of target quantity, must be in [0, 1].
        if self.rebalance_band_pct < 0 or self.rebalance_band_pct > 1:
            raise ValueError(
                f"rebalance_band_pct must satisfy 0 <= rebalance_band_pct <= 1, "
                f"got {self.rebalance_band_pct}"
            )
        # limit_timeout_bars: 0 means abort (cancel, no market fallback) on
        # the same bar, >0 means chase. Negative has no meaning in either
        # branch.
        if self.limit_timeout_bars < 0:
            raise ValueError(f"limit_timeout_bars must be >= 0, got {self.limit_timeout_bars}")
        # limit_chase_max_bars: None (unbounded) or >= 0. Negative has no
        # meaning (there is no such thing as a negative attempt count).
        if self.limit_chase_max_bars is not None and self.limit_chase_max_bars < 0:
            raise ValueError(
                f"limit_chase_max_bars must be >= 0 or None, got {self.limit_chase_max_bars}"
            )

        # max_pyramids: optional; if set, must be >= 1 (None = unlimited).
        if self.max_pyramids is not None and self.max_pyramids < 1:
            raise ValueError(
                f"max_pyramids must be >= 1 when set (use None for unlimited), "
                f"got {self.max_pyramids}"
            )

        # execution_policy: must be in the allowlist.
        if self.execution_policy not in VALID_EXECUTION_POLICIES:
            raise ValueError(
                f"execution_policy {self.execution_policy!r} is not valid. "
                f"Valid policies: {VALID_EXECUTION_POLICIES}"
            )

        # market_rule_policy: must be in the allowlist.
        if self.market_rule_policy not in VALID_MARKET_RULE_POLICIES:
            raise ValueError(
                f"market_rule_policy {self.market_rule_policy!r} is not valid. "
                f"Valid policies: {VALID_MARKET_RULE_POLICIES}"
            )

    def _validate_market_making(self) -> None:
        # limit_retreat requires a positive max_position_usd (used as divisor
        # in the retreat formula; zero or negative causes division errors and
        # is economically meaningless).
        if self.max_position_usd is not None and not self.max_position_usd > 0:
            raise ValueError(f"max_position_usd must be > 0 or None, got {self.max_position_usd}")

        # theo_std_bps and base_edge_bps: general-purpose bps params; negative
        # values are economically meaningless (spread/std cannot be negative).
        if self.theo_std_bps < 0:
            raise ValueError(f"theo_std_bps must be >= 0, got {self.theo_std_bps}")
        if self.base_edge_bps < 0:
            raise ValueError(f"base_edge_bps must be >= 0, got {self.base_edge_bps}")

        # diming_levels: must be >= 0 (0 = disabled).
        if self.diming_levels < 0:
            raise ValueError(f"diming_levels must be >= 0, got {self.diming_levels}")

        # diming_protection_bps: must be >= 0 (0 = no protection, always dim).
        if self.diming_protection_bps < 0:
            raise ValueError(
                f"diming_protection_bps must be >= 0, got {self.diming_protection_bps}"
            )

        # tick_size and spread_fraction: must be strictly positive (used as
        # multipliers in the diming formula; zero or negative yields nonsensical
        # tick sizes and spread estimates).
        if self.tick_size <= 0:
            raise ValueError(f"tick_size must be > 0, got {self.tick_size}")
        if self.spread_fraction <= 0:
            raise ValueError(f"spread_fraction must be > 0, got {self.spread_fraction}")

    @property
    def resolved_maker_fees_bps(self) -> float:
        """Maker fee rate, falling back to the taker/flat rate when unset."""
        return self.fees_maker_bps if self.fees_maker_bps is not None else self.fees_bps
