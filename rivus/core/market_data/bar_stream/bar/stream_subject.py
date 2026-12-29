"""Subject names of the bar stream: ``bars.<feed>.<frequency>.<instrument>``.

Every token is percent-encoded, ``.`` included, so an id can never add a token or wildcard.
"""

from __future__ import annotations

from urllib.parse import quote

from rivus.core.market_data.bar_stream.constant import (
    BAR_SUBJECT_ROOT,
    MAX_SUBJECT_TOKEN_LENGTH,
    WATERMARK_SUBJECT_ROOT,
)
from rivus.core.market_data.bar_stream.stream.key import StreamKey
from rivus.core.market_data.bar_stream.subject_text import require_encodable
from rivus.core.market_data.bar_stream.trade_print_screen import safe_log_text


def _encode_token(text: str) -> str:
    if not require_encodable(text, "a subject token"):
        raise ValueError("a subject token cannot be empty")
    token = quote(text, safe="").replace(".", "%2E")
    if len(token) > MAX_SUBJECT_TOKEN_LENGTH:
        raise ValueError(f"a subject token of {len(token)} characters exceeds the limit")
    return token


def feed_of(instrument_id: str) -> str:
    feed, separator, _ = instrument_id.partition(":")
    if not separator or not feed:
        raise ValueError(f"instrument id {safe_log_text(instrument_id)} has no 'feed:' prefix")
    return feed


def bar_subject(stream: StreamKey) -> str:
    feed = feed_of(stream.instrument_id)
    name = stream.instrument_id[len(feed) + 1 :]
    return ".".join(
        (
            BAR_SUBJECT_ROOT,
            _encode_token(feed),
            _encode_token(stream.frequency),
            _encode_token(name),
        )
    )


def watermark_subject(feed: str, frequency: str, shard_index: int) -> str:
    if shard_index < 0:
        raise ValueError(f"shard index must not be negative, got {shard_index}")
    return ".".join(
        (
            WATERMARK_SUBJECT_ROOT,
            _encode_token(feed),
            _encode_token(frequency),
            str(shard_index),
        )
    )
