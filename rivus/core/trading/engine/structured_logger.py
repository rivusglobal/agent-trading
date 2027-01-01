"""Structured JSON event log of the trading engine (evaluations, signals, orders, fills, closes).
Each event is one JSON line at INFO on the ``trading_engine.structured`` logger, where handlers
attach.
"""

import json
import logging
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
from enum import Enum
from typing import TYPE_CHECKING, Dict, Optional

from rivus.core.contracts.portfolio import Trade
from rivus.core.contracts.signal import Signal

if TYPE_CHECKING:
    from rivus.core.trading.engine.strategy.evaluation import StrategyDecisionDetail


class StructuredEventType(str, Enum):
    """Event type labels emitted in structured log JSON."""

    STRATEGY_EVALUATED = "STRATEGY_EVALUATED"
    STRATEGY_EVALUATION_SKIPPED = "STRATEGY_EVALUATION_SKIPPED"
    SIGNAL_GENERATED = "SIGNAL_GENERATED"
    ORDER_SUBMITTED = "ORDER_SUBMITTED"
    ORDER_FILLED = "ORDER_FILLED"
    TRADE_CLOSED = "TRADE_CLOSED"
    ORDER_TELEMETRY = "ORDER_TELEMETRY"
    ORDER_FILL_TELEMETRY = "ORDER_FILL_TELEMETRY"
    FUNDING_CHARGED = "FUNDING_CHARGED"


class OrderTelemetryStatus(str, Enum):
    """Resolution status of an order submission attempt."""

    ACCEPTED = "accepted"
    DECLINED = "declined"
    UNKNOWN = "unknown"


class FillLiquidity(str, Enum):
    """Maker/taker liquidity classification for a single fill."""

    MAKER = "maker"
    TAKER = "taker"
    UNKNOWN = "unknown"


def liquidity_from_is_maker(is_maker: Optional[bool]) -> FillLiquidity:
    """Map ``Fill.is_maker`` / ``Trade.is_maker`` to ``FillLiquidity`` without guessing."""
    if is_maker is True:
        return FillLiquidity.MAKER
    if is_maker is False:
        return FillLiquidity.TAKER
    return FillLiquidity.UNKNOWN


_MAX_TELEMETRY_TEXT_CHARS = 500
_REDACTED = "[REDACTED]"
_ANSI_ESCAPE_RE = re.compile(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\))")
_SENSITIVE_KEYS = (
    r"(?:ok-access-(?:key|sign|passphrase)|cb-access-(?:key|sign|passphrase)"
    r"|apca-api-(?:key-id|secret-key)|poly_(?:api_key|secret|passphrase|signature)"
    r"|x-api-key|api[_-]?key|api[_-]?secret|access[_-]?token|refresh[_-]?token"
    r"|id[_-]?token|auth[_-]?token|private[_-]?key|client[_-]?secret"
    r"|authorization|passphrase|password|secret|signature|token|funder)"
)
_SCRUB_PATTERNS = (
    # Authorization / Bearer / Basic tokens (raw headers or JSON/dict quoted)
    re.compile(
        r"(?i)(?<![A-Za-z0-9_-])([\"']?authorization[\"']?\s*[:=]\s*[\"']?)"
        r"(?:bearer|basic)\s+[^\"'\s,;}\])]+([\"']?)"
    ),
    re.compile(r"(?i)\b((?:bearer|basic)\s+)[A-Za-z0-9._~+/=-]{8,}"),
    # JWTs
    re.compile(r"()\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}"),
    # OpenAI / sk- style secret tokens
    re.compile(r"(?i)()\bsk-[A-Za-z0-9._-]+"),
    # Sensitive header or key/value pairs with double-quoted values
    re.compile(rf"(?i)(?<![A-Za-z0-9_-])([\"']?{_SENSITIVE_KEYS}[\"']?\s*[:=]\s*\")[^\"]*(\")"),
    # Sensitive header or key/value pairs with single-quoted values
    re.compile(rf"(?i)(?<![A-Za-z0-9_-])([\"']?{_SENSITIVE_KEYS}[\"']?\s*[:=]\s*')[^']*(')"),
    # Sensitive header or key/value pairs with unquoted values
    re.compile(
        rf"(?i)(?<![A-Za-z0-9_-])([\"']?{_SENSITIVE_KEYS}[\"']?\s*[:=]\s*)[^\"'\s&,;}}\])]+()"
    ),
    # URL userinfo credentials with or without password across http(s) and ws(s)
    re.compile(r"(?i)((?:https?|wss?)://)[^/\s@]+@"),
)


def scrub_telemetry_text(
    text: Optional[str], *, max_length: int = _MAX_TELEMETRY_TEXT_CHARS
) -> Optional[str]:
    """Remove auth headers, URL tokens, credentials and control characters from telemetry text."""
    if text is None:
        return None
    stripped_ansi = _ANSI_ESCAPE_RE.sub(" ", text)
    cleaned = re.sub(r"[\x00-\x1f\x7f]+", " ", stripped_ansi).strip()
    if not cleaned:
        return None
    for pattern in _SCRUB_PATTERNS:
        if pattern.groups == 2:
            cleaned = pattern.sub(rf"\1{_REDACTED}\2", cleaned)
        else:
            cleaned = pattern.sub(rf"\1{_REDACTED}", cleaned)
    if len(cleaned) > max_length:
        cleaned = cleaned[:max_length]
    return cleaned


def _to_utc_optional(value: Optional[datetime]) -> Optional[datetime]:
    if value is None or value != value:
        return None
    if value.tzinfo is None or value.utcoffset() is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _finite_decimal_or_none(value: Optional[Decimal]) -> Optional[Decimal]:
    if value is None or value.is_nan() or not value.is_finite():
        return None
    return value


class StrategyEvaluationState(str, Enum):
    """Outcome of a completed strategy dispatch."""

    HOLD = "hold"
    BUY = "buy"
    SELL = "sell"


class StrategyExecutionState(str, Enum):
    """Engine execution disposition for returned strategy signals."""

    EXECUTION_ELIGIBLE = "execution_eligible"
    WARMUP_SUPPRESSED = "warmup_suppressed"
    ALPHA_ONLY = "alpha_only"


class StrategyEvaluationSkipReason(str, Enum):
    """Reason a strategy evaluation was intentionally not dispatched."""

    DATA_SYNC_PAUSED = "data_sync_paused"


structured_logger = logging.getLogger("trading_engine.structured")


@dataclass(frozen=True)
class EvaluationSpan:
    """``count`` consecutive evaluations (or skips) of one instrument at one frequency, from
    ``first_at`` to ``last_at``; ``timestamp`` stamps the event."""

    timestamp: datetime
    instrument_id: str
    frequency: str
    count: int
    first_at: datetime
    last_at: datetime


@dataclass(frozen=True)
class EvaluationSignals:
    """Engine execution state and, when signals were returned, their per-decision details.
    ``evaluation_id``, ``decision_index`` and ``decision_count`` link the per-decision records
    of one multi-signal dispatch."""

    execution_state: StrategyExecutionState
    signal_details: list[dict[str, object]]
    evaluation_id: Optional[str] = None
    decision_index: Optional[int] = None
    decision_count: Optional[int] = None


@dataclass(frozen=True)
class QueuedOrder:
    """A pending order as queued: ``quantity`` unsigned, ``side`` buy or sell."""

    order_id: str
    instrument_id: str
    side: str
    quantity: Decimal
    order_type: str
    price: Optional[Decimal]


@dataclass(frozen=True)
class OrderTelemetryEvent:
    """Immutable order-submission telemetry emitted once submission resolves."""

    order_id: str
    client_order_id: Optional[str]
    exchange_order_id: Optional[str]
    mode: str
    venue: str
    instrument_id: str
    side: str
    order_type: str
    quantity: Decimal
    limit_price: Optional[Decimal]
    stop_price: Optional[Decimal]
    reduce_only: bool
    status: OrderTelemetryStatus
    decline_reason: Optional[str] = None
    signal_id: Optional[str] = None
    signal_bar_ts: Optional[datetime] = None
    signal_bar_price: Optional[Decimal] = None
    sent_at: Optional[datetime] = None
    confirmed_at: Optional[datetime] = None
    send_best_bid: Optional[Decimal] = None
    send_best_ask: Optional[Decimal] = None
    send_quote_as_of: Optional[datetime] = None


@dataclass(frozen=True)
class OrderFillTelemetryEvent:
    """Immutable per-fill telemetry emitted once per individual execution fill."""

    order_id: str
    fill_id: str
    instrument_id: str
    side: str
    filled_at: datetime
    price: Decimal
    size: Decimal
    fee: Decimal
    base_fee: Decimal
    liquidity: FillLiquidity


@dataclass(frozen=True)
class FundingChargedEvent:
    """Immutable perp funding charge emitted once a settlement is booked to the trade log."""

    timestamp: datetime
    settled_at: datetime
    trade_id: str
    instrument_id: str
    quantity: Decimal
    mark_price: Decimal
    funding_rate: Decimal
    fees_paid: Decimal
    funding_pnl: Decimal


def _decimal_default(obj):
    """JSON serializer for Decimal and datetime."""
    if isinstance(obj, Decimal):
        return str(obj)
    if isinstance(obj, datetime):
        return obj.isoformat()
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")


def _emit(event: dict, *, allow_nan: bool = True) -> None:
    """Emit a structured log entry as a single-line JSON string.

    The level check precedes ``json.dumps``: serializing dropped events dominated backtest cost.
    """
    if not structured_logger.isEnabledFor(logging.INFO):
        return
    structured_logger.info(json.dumps(event, default=_decimal_default, allow_nan=allow_nan))


def log_strategy_evaluated(
    span: EvaluationSpan,
    evaluation_state: StrategyEvaluationState,
    signal_count: int,
    signals: Optional[EvaluationSignals] = None,
    diagnostics: Optional[Dict[str, object]] = None,
) -> None:
    """Log engine-owned strategy evaluation metadata.

    Everything except ``diagnostics`` is engine-owned and deliberately
    excludes strategy context and configuration. ``diagnostics`` is the one
    strategy-authored field: when the strategy called
    ``StrategyBase.set_evaluation_diagnostics`` for this evaluation, its
    already-bounded ``{"message": ..., "fields": {...}}`` record is carried
    verbatim; when it did not, the key is absent entirely. ``hold`` events may
    represent multiple consecutive completed evaluations; decision events
    always represent one evaluation. Signal details are the strategy's
    pre-risk target contract, not proof that an order was submitted.
    """
    event: dict[str, object] = {
        "event_type": StructuredEventType.STRATEGY_EVALUATED,
        "timestamp": span.timestamp,
        "instrument_id": span.instrument_id,
        "frequency": span.frequency,
        "evaluation_state": evaluation_state,
        "evaluation_count": span.count,
        "first_evaluated_at": span.first_at,
        "last_evaluated_at": span.last_at,
        "signal_count": signal_count,
    }
    if signals is not None:
        event["execution_state"] = signals.execution_state
        if signals.signal_details:
            if signals.evaluation_id is not None:
                event["evaluation_id"] = signals.evaluation_id
            if signals.decision_index is not None:
                event["decision_index"] = signals.decision_index
            if signals.decision_count is not None:
                event["decision_count"] = signals.decision_count
    if diagnostics is not None:
        event["diagnostics"] = diagnostics
    if signals is not None and signals.signal_details:
        signal_details = signals.signal_details
        event["decision_stage"] = "strategy_output_pre_risk"
        event["authoritative_execution_event"] = StructuredEventType.ORDER_SUBMITTED
        event["signal_details"] = signal_details
        if len(signal_details) == 1:
            # Keep each operator decision easy to query without parsing a
            # nested list. A multi-signal strategy dispatch is emitted as one
            # decision record per signal, linked by ``evaluation_id``.
            detail = signal_details[0]
            for key in (
                "signal_instrument_id",
                "signal_type",
                "effective_direction",
                "target_value",
                "current_position_quantity",
                "effective_order_quantity",
                "target_position_quantity",
                "order_type",
                "reason",
            ):
                event[key] = detail[key]
    _emit(event)


def log_strategy_evaluation_skipped(
    span: EvaluationSpan, skip_reason: StrategyEvaluationSkipReason
) -> None:
    """Log engine-owned metadata for strategy evaluations that were not run."""
    _emit(
        {
            "event_type": StructuredEventType.STRATEGY_EVALUATION_SKIPPED,
            "timestamp": span.timestamp,
            "instrument_id": span.instrument_id,
            "frequency": span.frequency,
            "skip_reason": skip_reason,
            "skipped_count": span.count,
            "first_skipped_at": span.first_at,
            "last_skipped_at": span.last_at,
        }
    )


def log_signal_generated(signal: Signal, detail: "StrategyDecisionDetail") -> None:
    """Log a signal the engine accepted and queued, with the sizing that queued it."""
    _emit(
        {
            "event_type": StructuredEventType.SIGNAL_GENERATED,
            "timestamp": signal.timestamp,
            "signal_id": signal.signal_id,
            "instrument_id": signal.instrument_id,
            "signal_type": signal.signal_type.value,
            "direction": detail.effective_direction.value,
            "value": signal.value,
            "confidence": signal.confidence,
            "order_type": signal.order_type.value,
            "reason": signal.reason,
            "signal_count": 1,
            "decision_stage": "post_risk_accepted",
            "authoritative_execution_event": StructuredEventType.ORDER_SUBMITTED,
            "current_position_quantity": detail.current_position_quantity,
            "effective_order_quantity": detail.effective_order_quantity,
            "target_position_quantity": detail.target_position_quantity,
        }
    )


def log_order_submitted(
    timestamp: datetime, order: QueuedOrder, reason: Optional[str] = None
) -> None:
    """Log an order submission event."""
    _emit(
        {
            "event_type": StructuredEventType.ORDER_SUBMITTED,
            "timestamp": timestamp,
            "order_id": order.order_id,
            "instrument_id": order.instrument_id,
            "side": order.side,
            "quantity": order.quantity,
            "order_type": order.order_type,
            "price": order.price,
            "reason": reason,
        }
    )


def log_order_filled(trade: Trade) -> None:
    """Log an order fill event.

    ``trade.fill_proportion`` is simulated-fill metadata and ``None`` for live fills.
    """
    _emit(
        {
            "event_type": StructuredEventType.ORDER_FILLED,
            "timestamp": trade.timestamp,
            "instrument_id": trade.instrument_id,
            "fill_price": trade.price,
            "quantity": trade.quantity,
            "fill_type": trade.fill_type,
            "fees_paid": trade.fees,
            "reason": trade.reason,
            "fill_proportion": trade.fill_proportion,
        }
    )


def log_trade_closed(
    trade: Trade,
    entry_price: Decimal,
    quantity: Decimal,
    pnl: Decimal,
    pnl_pct: Decimal,
) -> None:
    """Log the closing ``trade`` (exit price, timestamp and reason come from it) with the closed
    ``quantity`` and realized P&L against ``entry_price``."""
    _emit(
        {
            "event_type": StructuredEventType.TRADE_CLOSED,
            "timestamp": trade.timestamp,
            "instrument_id": trade.instrument_id,
            "entry_price": entry_price,
            "exit_price": trade.price,
            "quantity": quantity,
            "pnl": pnl,
            "pnl_pct": pnl_pct,
            "reason": trade.reason,
        }
    )


def log_order_telemetry(record: OrderTelemetryEvent) -> None:
    """Emit a single-line JSON ``ORDER_TELEMETRY`` event once ``submit_order`` resolves."""
    quantity = _finite_decimal_or_none(record.quantity)
    if quantity is None:
        logging.getLogger(__name__).warning(
            "order_telemetry_skipped_non_finite_quantity",
            extra={"order_id": record.order_id, "instrument_id": record.instrument_id},
        )
        return
    _emit(
        {
            "event_type": StructuredEventType.ORDER_TELEMETRY.value,
            "order_id": record.order_id,
            "client_order_id": record.client_order_id,
            "exchange_order_id": record.exchange_order_id,
            "mode": record.mode,
            "venue": record.venue,
            "instrument_id": record.instrument_id,
            "side": record.side,
            "order_type": record.order_type,
            "quantity": abs(quantity),
            "limit_price": _finite_decimal_or_none(record.limit_price),
            "stop_price": _finite_decimal_or_none(record.stop_price),
            "reduce_only": bool(record.reduce_only),
            "status": record.status.value,
            "decline_reason": scrub_telemetry_text(record.decline_reason),
            "signal_id": record.signal_id,
            "signal_bar_ts": _to_utc_optional(record.signal_bar_ts),
            "signal_bar_price": _finite_decimal_or_none(record.signal_bar_price),
            "sent_at": _to_utc_optional(record.sent_at),
            "confirmed_at": _to_utc_optional(record.confirmed_at),
            "send_best_bid": _finite_decimal_or_none(record.send_best_bid),
            "send_best_ask": _finite_decimal_or_none(record.send_best_ask),
            "send_quote_as_of": _to_utc_optional(record.send_quote_as_of),
        },
        allow_nan=False,
    )


def log_order_fill_telemetry(record: OrderFillTelemetryEvent) -> None:
    """Emit a single-line JSON ``ORDER_FILL_TELEMETRY`` event for one raw fill."""
    price = _finite_decimal_or_none(record.price)
    size = _finite_decimal_or_none(record.size)
    fee = _finite_decimal_or_none(record.fee)
    base_fee = _finite_decimal_or_none(record.base_fee)
    if price is None or size is None or fee is None or base_fee is None:
        logging.getLogger(__name__).warning(
            "order_fill_telemetry_skipped_non_finite_number",
            extra={
                "order_id": record.order_id,
                "fill_id": record.fill_id,
                "instrument_id": record.instrument_id,
            },
        )
        return
    _emit(
        {
            "event_type": StructuredEventType.ORDER_FILL_TELEMETRY.value,
            "order_id": record.order_id,
            "fill_id": record.fill_id,
            "instrument_id": record.instrument_id,
            "side": record.side,
            "filled_at": _to_utc_optional(record.filled_at),
            "price": price,
            "size": abs(size),
            "fee": fee,
            "base_fee": base_fee,
            "liquidity": record.liquidity.value,
        },
        allow_nan=False,
    )


def log_funding_charged(record: FundingChargedEvent) -> None:
    """Emit a single-line JSON ``FUNDING_CHARGED`` event once a funding line is saved."""
    quantity = _finite_decimal_or_none(record.quantity)
    mark_price = _finite_decimal_or_none(record.mark_price)
    funding_rate = _finite_decimal_or_none(record.funding_rate)
    fees_paid = _finite_decimal_or_none(record.fees_paid)
    funding_pnl = _finite_decimal_or_none(record.funding_pnl)
    if (
        quantity is None
        or mark_price is None
        or funding_rate is None
        or fees_paid is None
        or funding_pnl is None
    ):
        logging.getLogger(__name__).warning(
            "funding_charged_skipped_non_finite_number",
            extra={
                "trade_id": record.trade_id,
                "instrument_id": record.instrument_id,
            },
        )
        return
    _emit(
        {
            "event_type": StructuredEventType.FUNDING_CHARGED.value,
            "timestamp": _to_utc_optional(record.timestamp),
            "settled_at": _to_utc_optional(record.settled_at),
            "trade_id": record.trade_id,
            "instrument_id": record.instrument_id,
            "quantity": quantity,
            "mark_price": mark_price,
            "funding_rate": funding_rate,
            "fees_paid": fees_paid,
            "funding_pnl": funding_pnl,
        },
        allow_nan=False,
    )
