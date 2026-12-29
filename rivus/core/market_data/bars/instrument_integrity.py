"""Instrument-identity integrity checks for the bar-cache write/read boundary.

A cached bar file is addressed by ``(instrument_id, frequency, window)``. Every
``Bar`` stored under that address must belong to that instrument: the cache key
IS the claim that it does, and every reader downstream (backtest replay, fill
decisions, feature computation) trusts it without re-checking.

If a ``Bar`` for contract A ever ends up in contract B's cache entry — a
mislabeled fetch, a cross-contaminated builder, a slug collision between two
instrument ids — nothing further down notices. The bar simply becomes B's price
history, and the first observable symptom is a fill or a feature value three
layers away from the defect, with no trace back to the swap.

These checks turn that into an immediate, located failure at the boundary where
the claim is made. They deliberately never filter a genuinely mismatched bar
out: a wrong instrument_id means the producer is wrong about which instrument
it fetched, so the "clean" remainder is not trustworthy either. This is the
same fail-loud contract
:func:`rivus.core.trading.engine.market.bar_liquidity.bar_has_tradeable_liquidity`
applies to an impossible volume, for the same reason — an impossible value is a
producer defect, not a case to be silently folded into a plausible answer.

An ABSENT identity — a null value, or the whole column missing — is a different
case and is not folded into the mismatch check: the row claims nothing rather
than claiming something wrong, so there is no conflict to fail on. It is not
silently accepted either. Absence is only ever legitimate for data written
before the writers backfilled the column; anything unlabelled reaching a
reader today is either such a pre-fix artifact still on disk or a live
label-stripping bug, and the two are indistinguishable from here. Both are
reported as a ``bar_cache_unlabelled_rows`` warning naming the counts, so the
second cannot hide behind the first.

This module owns the whole identity-claim policy — absent column, null row, and
conflicting row alike. Callers pass frames in unconditionally; they must not
pre-gate on the column's presence, or the absent-column case goes back to being
silent.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Sequence

import pandas as pd

from rivus.core.market_data.client import Bar


@dataclass(frozen=True)
class BarMismatchReport:
    """``mismatch_count`` of ``total_count`` bars under ``instrument_id`` carry another identity.

    ``actual_ids`` and ``timestamps`` are the already-capped samples quoted in the message.
    """

    operation: str
    instrument_id: str
    mismatch_count: int
    total_count: int
    actual_ids: tuple[str, ...]
    timestamps: tuple[str, ...]

    def message(self) -> str:
        return (
            f"{self.operation}: instrument-identity mismatch for {self.instrument_id!r} — "
            f"{self.mismatch_count} of {self.total_count} bars are labelled for a different "
            f"instrument. Mismatched instrument_id(s): "
            f"{list(self.actual_ids)}; affected timestamp(s): "
            f"{list(self.timestamps)}. Bars are only ever cached under the instrument they were "
            "fetched for, so this is cross-contamination in the fetch/cache pipeline, "
            "not a droppable subset — the offending bars are never silently filtered "
            "and the matching remainder is not trustworthy either."
        )


logger = logging.getLogger(__name__)

# Mismatch errors report at most this many distinct offending instrument ids and
# offending timestamps. A cross-contamination bug typically corrupts a whole
# window, and an unbounded error string would be unreadable (and unloggable);
# the counts in the message stay exact, only the samples are capped.
MAX_REPORTED_MISMATCHES = 5


class BarInstrumentMismatchError(ValueError):
    """A bar is labelled for an instrument other than the one it is stored under.

    A ``ValueError`` subtype rather than a bare ``ValueError`` so
    ``HistoricalDataFetcher.fetch_bars`` can re-raise it past its broad
    "corrupt cache file, re-fetch" handler. Cross-contamination is a producer
    defect, not an unreadable file, and must not be quietly reclassified as a
    cache miss — the same reason ``BarCoverageManifestError`` is re-raised
    there.
    """


def assert_bars_match_instrument(bars: Sequence[Bar], instrument_id: str, operation: str) -> None:
    """Raise if any bar in ``bars`` is labelled for an instrument other than
    ``instrument_id``.

    Args:
        bars: The bar sequence about to be written under ``instrument_id``.
        instrument_id: The instrument whose cache entry is being written.
        operation: Call-site name, quoted in the error so the failing boundary
            is identifiable from the message alone.

    Raises:
        BarInstrumentMismatchError: At least one bar carries a different
            ``instrument_id``.
    """
    mismatched = [bar for bar in bars if bar.instrument_id != instrument_id]
    if not mismatched:
        return
    raise _mismatch_error(
        BarMismatchReport(
            operation=operation,
            instrument_id=instrument_id,
            mismatch_count=len(mismatched),
            total_count=len(bars),
            actual_ids=tuple(
                sorted({bar.instrument_id for bar in mismatched})[:MAX_REPORTED_MISMATCHES]
            ),
            timestamps=tuple(
                bar.timestamp.isoformat() for bar in mismatched[:MAX_REPORTED_MISMATCHES]
            ),
        )
    )


def assert_frame_matches_instrument(df: pd.DataFrame, instrument_id: str, operation: str) -> None:
    """Raise if any row of ``df`` carries an ``instrument_id`` other than
    ``instrument_id``.

    The read-side counterpart of :func:`assert_bars_match_instrument`. It catches
    corruption that is ALREADY on disk — a cache entry written before these
    checks existed, or by a path that bypasses them — which a write-side check
    alone can never reach.

    Rows carrying NO identity claim — a null value, or the whole
    ``instrument_id`` column absent — cannot be a mismatch and do not raise, but
    they are never passed over in silence: each such frame logs one
    ``bar_cache_unlabelled_rows`` warning. The only legitimate source of an
    unlabelled row today is a consolidated file written before the writers
    backfilled the label; a warning keeps a
    future label-STRIPPING bug visible instead of letting it inherit the
    legacy path's silence.

    Args:
        df: A decoded bar frame. Pass it in unconditionally — do NOT pre-gate on
            ``"instrument_id" in df.columns``; the absent-column case is handled
            (and reported) here.
        instrument_id: The instrument the frame was read for.
        operation: Call-site name, quoted in the error.

    Raises:
        BarInstrumentMismatchError: At least one row carries a different,
            non-null ``instrument_id``.
    """
    if "instrument_id" not in df.columns:
        _warn_unlabelled(df, df, instrument_id=instrument_id, operation=operation)
        return

    present = df["instrument_id"].notna()
    if not present.all():
        _warn_unlabelled(df, df[~present], instrument_id=instrument_id, operation=operation)
    mismatched = df[present & (df["instrument_id"].astype(str) != instrument_id)]
    if mismatched.empty:
        return
    sample = mismatched.head(MAX_REPORTED_MISMATCHES)
    raise _mismatch_error(
        BarMismatchReport(
            operation=operation,
            instrument_id=instrument_id,
            mismatch_count=len(mismatched),
            total_count=len(df),
            actual_ids=tuple(
                sorted(set(mismatched["instrument_id"].astype(str).to_list()))[
                    :MAX_REPORTED_MISMATCHES
                ]
            ),
            timestamps=tuple(pd.Timestamp(ts).isoformat() for ts in sample["timestamp"].to_list()),
        )
    )


def _warn_unlabelled(
    df: pd.DataFrame, unlabelled: pd.DataFrame, *, instrument_id: str, operation: str
) -> None:
    """Report rows that make no identity claim — one warning per frame.

    Not an error: pre-backfill consolidated files still on disk legitimately
    carry unlabelled rows, and raising would break every read of them.
    """
    # ponytail: warn, don't raise, because pre-fix feathers on disk still carry
    # nulls; escalate to a hard raise once a fleet sweep confirms zero
    # unlabelled rows remain.
    if unlabelled.empty:
        return
    logger.warning(
        "bar_cache_unlabelled_rows",
        extra={
            "operation": operation,
            "instrument_id": instrument_id,
            "unlabelled_rows": len(unlabelled),
            "total_rows": len(df),
            "sample_timestamps": [
                pd.Timestamp(ts).isoformat()
                for ts in unlabelled["timestamp"].head(MAX_REPORTED_MISMATCHES).to_list()
            ],
        },
    )


def _mismatch_error(report: BarMismatchReport) -> BarInstrumentMismatchError:
    """Build the shared fail-loud error for both check directions."""
    return BarInstrumentMismatchError(report.message())
