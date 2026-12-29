"""JSON wire form of one bar stream entry, shared by every publisher and subscriber.

The only place a bar stream payload is a dictionary, and it distrusts it: anything
malformed raises ``BarStreamDecodeError``, an unread schema or fold version
``VersionMismatchError``, an impossible bar ``InvalidSegmentError``, so poison-message
policy must catch ``SharedBarError``. Subject and position come from the broker, and a
payload on the wrong subject is rejected. Numerics are lossless text with
``numeric_kind``.
"""

from __future__ import annotations

import json
import math
import re
from datetime import datetime
from decimal import Decimal
from enum import Enum
from typing import Any, Optional, TypeVar

from rivus.core.infra.log.redaction import mask_secret_values
from rivus.core.market_data.bar_stream.bar.errors import BarStreamDecodeError
from rivus.core.market_data.bar_stream.constant import (
    MAX_DECIMAL_ADJUSTED_EXPONENT,
    MAX_DECIMAL_DIGITS,
    MAX_ENTRY_YEAR,
    MAX_STREAM_ENTRY_BYTES,
    MIN_ENTRY_YEAR,
)
from rivus.core.market_data.bar_stream.errors import VersionMismatchError
from rivus.core.market_data.bar_stream.feed.types import FeedWatermark
from rivus.core.market_data.bar_stream.shared.bar_producer_constant import MAX_LOG_DETAIL_CHARS
from rivus.core.market_data.bar_stream.shared.bar_record import (
    SCHEMA_VERSION_BY_FOLD,
    VENDOR_BAR_SCHEMA_VERSION,
    SealedBarRecord,
    decode_numeric,
    encode_numeric,
)
from rivus.core.market_data.bar_stream.stream.entry import (
    BarEntry,
    ClaimEntry,
    RetiredEntry,
    StreamEntry,
    WatermarkEntry,
)
from rivus.core.market_data.bar_stream.stream.key import StreamKey
from rivus.core.market_data.bar_stream.stream.retired import StreamRetired
from rivus.core.market_data.bar_stream.stream.types import StreamClaim
from rivus.core.market_data.bar_stream.trade_print_screen import safe_log_text
from rivus.core.market_data.bar_stream.types import EntryKind, NumericKind, PriceAdjustment
from rivus.core.market_data.bars.bar_builder import Frequency, Numeric
from rivus.core.market_data.errors.code import stored_class_name

# What ``encode_numeric`` can emit for a finite number: digits, sign, point, exponent. No
# underscores, spaces, ``nan`` or ``inf`` (which Python's float and Decimal would also accept).
_NUMERIC_TEXT = re.compile(r"-?[0-9]+(\.[0-9]+)?([eE][+-]?[0-9]+)?|-?\.[0-9]+([eE][+-]?[0-9]+)?")

_BAR_KEYS = frozenset(
    "kind instrument_id frequency start numeric_kind open high low close volume trade_count "
    "vwap buy_volume sell_volume seq producer_epoch fold_version schema_version".split()
)
# A vendor record (schema 2) is the same body plus the explicit adjustment declaration; the
# schema-1 key set, and so every existing record's bytes, is unchanged.
_VENDOR_BAR_KEYS = _BAR_KEYS | {"adjustment"}
_WATERMARK_KEYS = frozenset(
    "kind feed frequency shard_index shard_count sealed_through heartbeat_at producer_epoch "
    "fold_version schema_version".split()
)
# A vendor watermark (schema 2) declares the adjustment of the bars it seals; schema 1 is unchanged.
_VENDOR_WATERMARK_KEYS = _WATERMARK_KEYS | {"adjustment"}
_STREAM_EVENT_KEYS = frozenset("kind instrument_id frequency at epoch".split())
# A claim that marks an outage adds the outage start; a claim without one keeps its old bytes.
_GAP_CLAIM_KEYS = _STREAM_EVENT_KEYS | {"gap_start"}
# The seed-closing claim adds the seeded window; again a claim without it keeps its old bytes.
_SEED_CLAIM_KEYS = frozenset({"seeded_from", "seeded_through"})


def encode_entry(entry: StreamEntry) -> bytes:
    body: dict[str, Any] = {"kind": entry.kind.value}
    if isinstance(entry, BarEntry):
        body.update(_bar_to_dict(entry.bar))
    elif isinstance(entry, WatermarkEntry):
        body.update(_watermark_to_dict(entry.watermark))
    elif isinstance(entry, RetiredEntry):
        body.update(_stream_event_to_dict(entry.retired.stream))
        body.update(
            at=_encoded_time(entry.retired.retired_at, "at"), epoch=entry.retired.producer_epoch
        )
    else:
        claim = entry.claim
        body.update(_stream_event_to_dict(claim.stream))
        body.update(at=_encoded_time(claim.claimed_at, "at"), epoch=claim.producer_epoch)
        if claim.gap_start is not None:
            body["gap_start"] = _encoded_time(claim.gap_start, "gap_start")
        if claim.seeded_from is not None and claim.seeded_through is not None:
            body["seeded_from"] = _encoded_time(claim.seeded_from, "seeded_from")
            body["seeded_through"] = _encoded_time(claim.seeded_through, "seeded_through")
    data = json.dumps(body, separators=(",", ":"), sort_keys=True).encode("utf-8")
    if len(data) > MAX_STREAM_ENTRY_BYTES:
        raise BarStreamDecodeError(
            f"{safe_log_text(entry.subject)}: payload of {len(data)} bytes exceeds the limit"
        )
    # Anything a subscriber would refuse (an out-of-range integer, an unsupported version, ...)
    # is refused here, by the same code, so encode and decode cannot drift apart.
    decode_entry(entry.subject, entry.stream_seq, data)
    return data


def decode_entry(subject: str, stream_seq: int, data: bytes) -> StreamEntry:
    if len(data) > MAX_STREAM_ENTRY_BYTES:
        raise BarStreamDecodeError(
            f"{safe_log_text(subject)}: payload of {len(data)} bytes exceeds the limit"
        )
    try:
        body = json.loads(data.decode("utf-8"), object_pairs_hook=_no_duplicate_keys)
        return _decode(subject, stream_seq, body)
    except (
        KeyError,
        TypeError,
        AttributeError,
        RecursionError,
        ArithmeticError,  # decimal.InvalidOperation is not a ValueError
        ValueError,
    ) as error:
        if isinstance(error, BarStreamDecodeError):
            raise
        raise BarStreamDecodeError(
            f"{safe_log_text(subject)}: {stored_class_name(error)}: "
            f"{safe_log_text(str(error), MAX_LOG_DETAIL_CHARS)}"
        ) from None


def _decode(subject: str, stream_seq: int, body: object) -> StreamEntry:
    if not isinstance(body, dict):
        raise BarStreamDecodeError(f"{safe_log_text(subject)}: payload is not a JSON object")
    kind = _enum(EntryKind, body, "kind")
    if kind is EntryKind.BAR:
        vendor = body.get("schema_version") == VENDOR_BAR_SCHEMA_VERSION
        _require_keys(subject, kind, body, _VENDOR_BAR_KEYS if vendor else _BAR_KEYS)
        return BarEntry(subject, stream_seq, _bar_from_dict(body))
    if kind is EntryKind.WATERMARK:
        vendor = body.get("schema_version") == VENDOR_BAR_SCHEMA_VERSION
        _require_keys(subject, kind, body, _VENDOR_WATERMARK_KEYS if vendor else _WATERMARK_KEYS)
        return WatermarkEntry(subject, stream_seq, _watermark_from_dict(body))
    is_claim = kind is EntryKind.CLAIM
    has_gap = is_claim and "gap_start" in body
    has_seed = is_claim and "seeded_from" in body
    expected = _STREAM_EVENT_KEYS
    if has_gap:
        expected = expected | _GAP_CLAIM_KEYS
    if has_seed:
        expected = expected | _SEED_CLAIM_KEYS
    _require_keys(subject, kind, body, expected)
    stream = StreamKey(_text(body, "instrument_id"), _text(body, "frequency"))
    stamp = _time(body, "at")
    epoch = _integer(body, "epoch", minimum=1)
    if kind is EntryKind.RETIRED:
        return RetiredEntry(subject, stream_seq, StreamRetired(stream, stamp, epoch))
    gap_start = _time(body, "gap_start") if has_gap else None
    claim = StreamClaim(
        stream,
        stamp,
        epoch,
        gap_start,
        seeded_from=_time(body, "seeded_from") if has_seed else None,
        seeded_through=_time(body, "seeded_through") if has_seed else None,
    )
    return ClaimEntry(subject, stream_seq, claim)


def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    keys = [key for key, _ in pairs]
    if len(set(keys)) != len(keys):
        raise BarStreamDecodeError("duplicate key in payload")
    return dict(pairs)


def _require_keys(
    subject: str, kind: EntryKind, body: dict[str, Any], expected: frozenset[str]
) -> None:
    if set(body) != expected:
        # ``missing`` lists the expected CONSTANT keys (never wire text), so it needs no mask.
        raise BarStreamDecodeError(
            f"{safe_log_text(subject)}: keys differ from the {kind.value} entry: "
            f"missing {safe_log_text(repr(sorted(expected - set(body))), MAX_LOG_DETAIL_CHARS)}, "
            f"unknown {safe_log_text(_masked_key_list(set(body) - expected), MAX_LOG_DETAIL_CHARS)}"
        )


def _masked_key_list(keys: set[str]) -> str:
    """The sorted wire keys as a list repr, each key masked RAW first.

    ``safe_log_text`` masks only text that still holds the secret verbatim; a ``repr`` of the
    list escapes a PEM, a quote, a backslash or a non-printable character first, so the masker
    would no longer match it. The mask marker is plain ASCII, so the repr leaves it unchanged.
    """
    return repr([mask_secret_values(key) for key in sorted(keys)])


def _masked_wire_repr(value: object) -> str:
    """A wire value for an error message: a str masked RAW then repr'd, a number as its repr."""
    if type(value) is str:
        return repr(mask_secret_values(value))
    if type(value) in (int, float, bool) or value is None:
        return repr(value)
    return f"<{type(value).__name__}>"


def _text(body: dict[str, Any], key: str) -> str:
    value = body[key]
    if type(value) is not str:
        raise BarStreamDecodeError(f"{key} must be a string, got {type(value).__name__}")
    return value


def _integer(body: dict[str, Any], key: str, *, minimum: int) -> int:
    value = body[key]
    if type(value) is not int or value < minimum or value > 2**63 - 1:
        raise BarStreamDecodeError(
            f"{key} must be an integer in [{minimum}, 2**63), got "
            f"{safe_log_text(_masked_wire_repr(value))}"
        )
    return value


_E = TypeVar("_E", bound=Enum)


def _enum(cls: type[_E], body: dict[str, Any], key: str) -> _E:
    """``cls(body[key])``; a value outside the enum names the
    field and error type, never the value.
    """
    text = _text(body, key)
    try:
        return cls(text)
    except ValueError as error:
        raise BarStreamDecodeError(f"bad entry {key} ({stored_class_name(error)})") from None


def _time(body: dict[str, Any], key: str) -> datetime:
    text = _text(body, key)
    try:
        stamp = datetime.fromisoformat(text)
    except ValueError as error:
        # The parser's message embeds repr(text), which escapes a registered secret out of the
        # masker's reach: name the field and the error type, never the value.
        raise BarStreamDecodeError(
            f"bad entry timestamp {key} ({stored_class_name(error)})"
        ) from None
    return _plausible(stamp, key)


def _plausible(stamp: datetime, key: str) -> datetime:
    if not MIN_ENTRY_YEAR <= stamp.year <= MAX_ENTRY_YEAR:
        raise BarStreamDecodeError(
            f"{key} {stamp.isoformat()} is outside {MIN_ENTRY_YEAR}-{MAX_ENTRY_YEAR}"
        )
    return stamp


def _encoded_time(stamp: datetime, key: str) -> str:
    """The wire text of ``stamp``, held to the window every subscriber applies on decode."""
    return _plausible(stamp, key).isoformat()


def _numeric(text: object, kind: NumericKind, key: str) -> Numeric:
    if type(text) is not str:
        raise BarStreamDecodeError(f"{key} must be numeric text, got {type(text).__name__}")
    if _NUMERIC_TEXT.fullmatch(text) is None:
        raise BarStreamDecodeError(f"{key} is not canonical numeric text: {safe_log_text(text)}")
    value = decode_numeric(text, kind)
    if not (value.is_finite() if isinstance(value, Decimal) else math.isfinite(value)):
        raise BarStreamDecodeError(f"{key} must be finite, got {safe_log_text(text)}")
    if isinstance(value, Decimal):
        # A zero keeps its exponent and digits, so the bound applies to it as well.
        exponent = value.adjusted() if value != 0 else value.as_tuple().exponent
        if (
            abs(int(exponent)) > MAX_DECIMAL_ADJUSTED_EXPONENT
            or len(value.as_tuple().digits) > MAX_DECIMAL_DIGITS
        ):
            raise BarStreamDecodeError(f"{key} Decimal {safe_log_text(text)} is out of range")
    return value


def _encoded(value: Numeric, kind: NumericKind, key: str) -> str:
    """The wire text of ``value``, held to the limits every subscriber applies on decode."""
    text = encode_numeric(value)
    _numeric(text, kind, key)
    return text


def _optional_numeric(text: object, kind: NumericKind, key: str) -> Optional[Numeric]:
    return None if text is None else _numeric(text, kind, key)


def _check_versions(entry_kind: str, body: dict[str, Any]) -> None:
    fold = _integer(body, "fold_version", minimum=1)
    schema = _integer(body, "schema_version", minimum=1)
    if SCHEMA_VERSION_BY_FOLD.get(fold) != schema:
        raise VersionMismatchError(
            f"{entry_kind}: fold_version={fold} schema_version={schema}; this build reads "
            f"(fold_version: schema_version) {dict(SCHEMA_VERSION_BY_FOLD)}"
        )


def _stream_event_to_dict(stream: StreamKey) -> dict[str, Any]:
    return {"instrument_id": stream.instrument_id, "frequency": stream.frequency}


def _bar_to_dict(r: SealedBarRecord) -> dict[str, Any]:
    body = _bar_core_to_dict(r)
    if r.adjustment is not None:
        body["adjustment"] = r.adjustment.value
    return body


def _bar_core_to_dict(r: SealedBarRecord) -> dict[str, Any]:
    return {
        "instrument_id": r.instrument_id,
        "frequency": r.frequency.value,
        "start": _encoded_time(r.start, "start"),
        "numeric_kind": r.numeric_kind.value,
        "open": _encoded(r.open, r.numeric_kind, "open"),
        "high": _encoded(r.high, r.numeric_kind, "high"),
        "low": _encoded(r.low, r.numeric_kind, "low"),
        "close": _encoded(r.close, r.numeric_kind, "close"),
        "volume": _encoded(r.volume, r.numeric_kind, "volume"),
        "trade_count": r.trade_count,
        "vwap": None if r.vwap is None else _encoded(r.vwap, r.numeric_kind, "vwap"),
        "buy_volume": (
            None if r.buy_volume is None else _encoded(r.buy_volume, r.numeric_kind, "buy_volume")
        ),
        "sell_volume": (
            None
            if r.sell_volume is None
            else _encoded(r.sell_volume, r.numeric_kind, "sell_volume")
        ),
        "seq": r.seq,
        "producer_epoch": r.producer_epoch,
        "fold_version": r.fold_version,
        "schema_version": r.schema_version,
    }


def _bar_from_dict(body: dict[str, Any]) -> SealedBarRecord:
    _check_versions("bar", body)
    kind = _enum(NumericKind, body, "numeric_kind")
    buy: Optional[Numeric] = _optional_numeric(body["buy_volume"], kind, "buy_volume")
    sell: Optional[Numeric] = _optional_numeric(body["sell_volume"], kind, "sell_volume")
    return SealedBarRecord(
        instrument_id=_text(body, "instrument_id"),
        frequency=_enum(Frequency, body, "frequency"),
        start=_time(body, "start"),
        numeric_kind=kind,
        open=_numeric(body["open"], kind, "open"),
        high=_numeric(body["high"], kind, "high"),
        low=_numeric(body["low"], kind, "low"),
        close=_numeric(body["close"], kind, "close"),
        volume=_numeric(body["volume"], kind, "volume"),
        trade_count=(
            None if body["trade_count"] is None else _integer(body, "trade_count", minimum=0)
        ),
        vwap=_optional_numeric(body["vwap"], kind, "vwap"),
        buy_volume=buy,
        sell_volume=sell,
        seq=_integer(body, "seq", minimum=1),
        producer_epoch=_integer(body, "producer_epoch", minimum=1),
        fold_version=_integer(body, "fold_version", minimum=1),
        schema_version=_integer(body, "schema_version", minimum=1),
        adjustment=_enum(PriceAdjustment, body, "adjustment") if "adjustment" in body else None,
    )


def _watermark_to_dict(w: FeedWatermark) -> dict[str, Any]:
    body = _watermark_core_to_dict(w)
    if w.adjustment is not None:
        body["adjustment"] = w.adjustment.value
    return body


def _watermark_core_to_dict(w: FeedWatermark) -> dict[str, Any]:
    return {
        "feed": w.feed,
        "frequency": w.frequency,
        "shard_index": w.shard_index,
        "shard_count": w.shard_count,
        "sealed_through": _encoded_time(w.sealed_through, "sealed_through"),
        "heartbeat_at": _encoded_time(w.heartbeat_at, "heartbeat_at"),
        "producer_epoch": w.producer_epoch,
        "fold_version": w.fold_version,
        "schema_version": w.schema_version,
    }


def _watermark_from_dict(body: dict[str, Any]) -> FeedWatermark:
    _check_versions("watermark", body)
    return FeedWatermark(
        feed=_text(body, "feed"),
        frequency=_text(body, "frequency"),
        shard_index=_integer(body, "shard_index", minimum=0),
        shard_count=_integer(body, "shard_count", minimum=1),
        sealed_through=_time(body, "sealed_through"),
        heartbeat_at=_time(body, "heartbeat_at"),
        producer_epoch=_integer(body, "producer_epoch", minimum=1),
        fold_version=_integer(body, "fold_version", minimum=1),
        schema_version=_integer(body, "schema_version", minimum=1),
        adjustment=_enum(PriceAdjustment, body, "adjustment") if "adjustment" in body else None,
    )
