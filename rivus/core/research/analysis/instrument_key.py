"""Bare ticker, ``us_equity:`` fetch id and the serving vendor's id are one signal-frame key.

A generic US-equity series is served by exactly one vendor (see
:func:`rivus.core.market_data.series.vendor_pin.serving_vendor_ids`) and stored under that
vendor's id (``tiingo_iex:SPY``, ``yfinance_equity:SPY``), so a generic request matches a
sole matching vendor spelling of its symbol. If a score table carries more than one matching
variant column and no exact match, resolution fails closed
(:attr:`InstrumentSkipReason.AMBIGUOUS_VENDOR_COLUMN`) rather than guessing an order that can
disagree with ``vendor_pin``. A vendor-prefixed request is a provenance claim and stays exact.

:func:`instrument_key_variants` is the only alias between the spellings; never split
ids elsewhere. Only the first colon splits; matching is case-sensitive; a bare column
requested by two markets joins neither.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from enum import StrEnum

from rivus.core.market_data.bars.sources.us_equity_bar_source import (
    GENERIC_US_EQUITY_PREFIX,
    generic_us_equity_vendor_ids,
)


def instrument_key_variants(instrument_id: str) -> tuple[str, ...]:
    """Spellings of ``instrument_id`` that denote the same signal column."""
    text = str(instrument_id)
    if not text:
        return (text,)
    prefix, separator, rest = text.partition(":")
    if not separator:
        return (text, f"{GENERIC_US_EQUITY_PREFIX}:{text}", *generic_us_equity_vendor_ids(text))
    if prefix == GENERIC_US_EQUITY_PREFIX and rest and ":" not in rest:
        return (text, rest, *generic_us_equity_vendor_ids(rest))
    return (text,)


def _bare_symbol(instrument_id: str) -> str | None:
    """The ticker after the first colon, or the id itself when it has none."""
    _prefix, separator, rest = str(instrument_id).partition(":")
    if not separator:
        return instrument_id or None
    if rest and ":" not in rest:
        return rest
    return None


class InstrumentSkipReason(StrEnum):
    """Why a requested instrument is not scored."""

    NO_FRAME = "no_signal_frame"
    AMBIGUOUS_BARE_COLUMN = "ambiguous_bare_column"
    AMBIGUOUS_VENDOR_COLUMN = "ambiguous_vendor_column"
    NO_FINITE_SCORE = "no_finite_score"


@dataclass(frozen=True)
class InstrumentSkip:
    """One requested instrument that is not scored, and why."""

    instrument_id: str
    reason: InstrumentSkipReason


@dataclass(frozen=True)
class InstrumentColumnClaim:
    """One requested id joined to a signal column, or skipped with a reason."""

    instrument_id: str
    column: str | None
    reason: InstrumentSkipReason | None


def _bare_blocked_ids(unique_requested: tuple[str, ...], column_set: set[str]) -> set[str]:
    """Requested ids that contest a bare ticker column with at least one other requested id."""
    bare_claimants: dict[str, list[str]] = {}
    for instrument_id in unique_requested:
        bare = _bare_symbol(instrument_id)
        if bare is None or bare not in column_set:
            continue
        # A prefixed id with its own exact column does not contest the bare ticker.
        if instrument_id in column_set and instrument_id != bare:
            continue
        bare_claimants.setdefault(bare, []).append(instrument_id)
    return {
        instrument_id for ids in bare_claimants.values() if len(ids) > 1 for instrument_id in ids
    }


def _resolve_single_candidate(
    instrument_id: str, column_set: set[str]
) -> tuple[str | None, InstrumentSkipReason | None]:
    if instrument_id in column_set:
        return instrument_id, None
    matches = tuple(
        dict.fromkeys(
            variant for variant in instrument_key_variants(instrument_id) if variant in column_set
        )
    )
    if len(matches) == 1:
        return matches[0], None
    if len(matches) > 1:
        return None, InstrumentSkipReason.AMBIGUOUS_VENDOR_COLUMN
    return None, InstrumentSkipReason.NO_FRAME


def resolve_instrument_columns(
    requested: Sequence[str], columns: Iterable[str]
) -> tuple[InstrumentColumnClaim, ...]:
    """Join ``requested`` ids to signal columns with fail-closed ambiguity rules.

    1. Cross-market bare-column guard: when a bare column is present and two or more distinct
       requested ids share that bare symbol (excluding prefixed ids that have their own exact
       column), none of those bare-contesting ids may claim it (``AMBIGUOUS_BARE_COLUMN``).
    2. Exact-match precedence: an unblocked id present verbatim in ``columns`` claims that column.
    3. Single-variant match: otherwise, if exactly one spelling in :func:`instrument_key_variants`
       is present in ``columns``, it is claimed; if two or more variant columns are present (e.g.
       both ``yfinance_equity:SPY`` and ``tiingo_iex:SPY`` for ``us_equity:SPY``), resolution
       fails closed (``AMBIGUOUS_VENDOR_COLUMN``) because the score table carries neither bar
       frequency nor coverage-ledger vendor pins.
    4. Shared-column collision: two distinct requested ids landing on the same column join neither
       (``AMBIGUOUS_BARE_COLUMN``).
    """
    column_set = {str(name) for name in columns}
    unique_requested = tuple(dict.fromkeys(requested))
    bare_blocked = _bare_blocked_ids(unique_requested, column_set)

    resolved: dict[str, tuple[str | None, InstrumentSkipReason | None]] = {}
    column_claimants: dict[str, list[str]] = {}
    for instrument_id in unique_requested:
        if instrument_id in bare_blocked:
            resolved[instrument_id] = (None, InstrumentSkipReason.AMBIGUOUS_BARE_COLUMN)
            continue
        column, reason = _resolve_single_candidate(instrument_id, column_set)
        resolved[instrument_id] = (column, reason)
        if column is not None:
            column_claimants.setdefault(column, []).append(instrument_id)
    contested_columns = {column for column, ids in column_claimants.items() if len(ids) > 1}

    claims: list[InstrumentColumnClaim] = []
    for instrument_id in requested:
        column, reason = resolved[instrument_id]
        if column is not None and column in contested_columns:
            claims.append(
                InstrumentColumnClaim(
                    instrument_id, None, InstrumentSkipReason.AMBIGUOUS_BARE_COLUMN
                )
            )
        else:
            claims.append(InstrumentColumnClaim(instrument_id, column, reason))
    return tuple(claims)
