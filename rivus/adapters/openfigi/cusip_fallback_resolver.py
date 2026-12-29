"""Resolve CUSIPs through an ordered source chain (Polygon, then OpenFIGI).

A source that cannot answer (credentials, non-2xx, transport, persistent rate limit)
is logged and skipped. Hits are persisted with per-source provenance. Unresolved
CUSIPs are returned and the caller fails on them (``UnresolvedCusipsError``):
nothing is dropped or guessed.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from datetime import date

from rivus.adapters.openfigi.constant import ISIN_KEY_LENGTH
from rivus.adapters.polygon.reference_client import PolygonRateLimitError
from rivus.adapters.sec.crosswalk_store import CusipCrosswalkStore, resolve_missing_cusips
from rivus.core.market_data.bars.ensure.deadline import EnsureDeadline
from rivus.core.market_data.baskets.errors import BasketDeadlineExpiredError
from rivus.core.market_data.errors.code import stored_class_name
from rivus.core.market_data.fields.ingestion.errors import CredentialsNotConfiguredError
from rivus.core.market_data.instruments.types import CusipSource

logger = logging.getLogger(__name__)

# What "this source cannot answer right now" looks like from the vendor clients. Anything else is a
# defect and propagates.
_SOURCE_UNUSABLE = (ConnectionError, PolygonRateLimitError, CredentialsNotConfiguredError)


def resolve_cusips_with_fallback(
    *,
    sources: Sequence[CusipSource],
    store: CusipCrosswalkStore,
    cusips: list[str],
    today: date,
    deadline: EnsureDeadline,
) -> set[str]:
    """CUSIPs still unresolved after every source has had its turn.

    Raises ``BasketDeadlineExpiredError`` before a chunk is asked once ``deadline`` has passed, and
    from inside a source's request (its clients clamp each timeout and backoff sleep to the budget
    left). Chunks already resolved are persisted; the chunk that was cut off writes nothing.
    """
    unresolved = {c for c in cusips if store.resolve(c) is None}
    for source in sources:
        if not unresolved:
            break
        # try/except confined to the vendor boundary (indeterministic I/O).
        try:
            client = source.make_client(deadline)
            pending = sorted(
                k for k in unresolved if source.accepts_isin or len(k) != ISIN_KEY_LENGTH
            )
            for i in range(0, len(pending), source.chunk_size):
                if deadline.expired():
                    raise BasketDeadlineExpiredError(
                        f"deadline expired before the next {source.name} chunk"
                    )
                resolve_missing_cusips(
                    client=client,
                    store=store,
                    cusips=pending[i : i + source.chunk_size],
                    today=today,
                    provenance=source.provenance,
                )
        except _SOURCE_UNUSABLE as exc:
            logger.warning(
                "cusip_source_unusable",
                extra={"source": source.name, "error_type": stored_class_name(exc)},
            )
        unresolved = {c for c in unresolved if store.resolve(c) is None}
        logger.info(
            "cusip_source_done", extra={"source": source.name, "still_unresolved": len(unresolved)}
        )
    return unresolved
