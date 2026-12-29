"""Which producer shard owns an instrument.

Producers shard a feed by instrument and consumers find the covering watermark with the
same function, so it must give the same answer in every process and Python version. The
built-in ``hash`` is salted per process and must never be used here.
"""

from __future__ import annotations

import hashlib

from rivus.core.market_data.bar_stream.constant import SHARD_HASH_DIGEST_BYTES
from rivus.core.market_data.bar_stream.subject_text import require_encodable


def shard_of(instrument_id: str, shard_count: int) -> int:
    if type(shard_count) is not int or shard_count < 1:
        raise ValueError(f"shard_count must be an int of at least 1, got {shard_count!r}")
    digest = hashlib.blake2b(
        require_encodable(instrument_id, "instrument_id").encode("utf-8"),
        digest_size=SHARD_HASH_DIGEST_BYTES,
    ).digest()
    return int.from_bytes(digest, "big") % shard_count
