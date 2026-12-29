"""Shared CUSIP<->ticker crosswalk resolver over ``nport_cusip_crosswalk.csv`` and its cold overlay.

One ticker may map to several CUSIPs (share classes), so ticker lookup returns a
``frozenset``, never one silently picked class.
"""

from __future__ import annotations

import csv
import io
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from rivus.adapters.sec.crosswalk_overlay_store import OVERLAY_KEY
from rivus.adapters.sec.crosswalk_store import (
    _FIELDNAMES,
    DEFAULT_CROSSWALK_PATH,
    PROVENANCE_HAND_VERIFIED,
)
from rivus.core.infra.storage.base import StorageBackend
from rivus.core.market_data.catalog.canonical import canonical_us_equity_ticker

# Packaged CSV crosswalk read via __file__-relative path below.
_WHEEL_PACKAGE_DATA: tuple[str, ...] = ("nport_cusip_crosswalk.csv",)

_PRIVATE_CROSSWALK_PATH = Path(__file__).parent / "nport_cusip_crosswalk_private.csv"
_CROSSWALK_PATH = DEFAULT_CROSSWALK_PATH


@dataclass(frozen=True)
class CusipCrosswalk:
    """Immutable CUSIP<->ticker crosswalk (packaged rows plus any cold-store overlay)."""

    cusip_to_ticker: Mapping[str, str]
    ticker_to_cusips: Mapping[str, frozenset[str]]

    def resolve_cusip_to_instrument_id(self, cusip: str) -> str:
        """Resolve a CUSIP to a catalog-normalized ``us_equity:<TICKER>`` instrument_id."""
        ticker = self.cusip_to_ticker.get(cusip)
        if ticker is None:
            raise KeyError(
                f"CUSIP {cusip!r} has no entry in the N-PORT CUSIP crosswalk "
                f"({_CROSSWALK_PATH}). Add a hand-verified row before this "
                "constituent can be included in a basket definition -- never "
                "silently dropped or fuzzy-matched by issuer name."
            )
        return f"us_equity:{canonical_us_equity_ticker(ticker)}"

    def resolve_ticker_to_cusips(self, ticker: str) -> frozenset[str]:
        """Resolve a bare catalog ticker to its crosswalk CUSIP row(s)."""
        cusips = self.ticker_to_cusips.get(canonical_us_equity_ticker(ticker))
        if not cusips:
            raise KeyError(
                f"Ticker {ticker!r} has no entry in the N-PORT CUSIP crosswalk "
                f"({_CROSSWALK_PATH}). Run `cli polygon-crosswalk` to resolve it "
                "before this instrument can be included in a 13F/N-PORT ingestion "
                "run -- never silently dropped or fuzzy-matched by issuer name."
            )
        return cusips


def _load_packaged_rows() -> tuple[dict[str, str], set[str]]:
    cusip_to_ticker: dict[str, str] = {}
    hand_verified: set[str] = set()
    with open(_CROSSWALK_PATH, newline="") as f:
        for row in csv.DictReader(f):
            cusip = row["cusip"].strip()
            ticker = row["ticker"].strip()
            if cusip and ticker:
                cusip_to_ticker[cusip] = ticker
                if (row.get("provenance") or "").strip() == PROVENANCE_HAND_VERIFIED:
                    hand_verified.add(cusip)
    return cusip_to_ticker, hand_verified


def _build_crosswalk(cusip_to_ticker: dict[str, str]) -> CusipCrosswalk:
    normalized: dict[str, str] = {}
    tickers: dict[str, set[str]] = {}
    for cusip, ticker in cusip_to_ticker.items():
        canonical = canonical_us_equity_ticker(ticker)
        normalized[cusip] = canonical
        tickers.setdefault(canonical, set()).add(cusip)
    return CusipCrosswalk(
        cusip_to_ticker=MappingProxyType(normalized),
        ticker_to_cusips=MappingProxyType(
            {ticker: frozenset(cusips) for ticker, cusips in tickers.items()}
        ),
    )


def _overlay_rows(data: bytes) -> list[tuple[str, str]]:
    text = data.decode("utf-8")
    if not text.strip():
        raise ValueError(f"CUSIP crosswalk overlay {OVERLAY_KEY!r} is empty")
    reader = csv.DictReader(io.StringIO(text, newline=""))
    if tuple(reader.fieldnames or ()) != _FIELDNAMES:
        raise ValueError(
            f"CUSIP crosswalk overlay {OVERLAY_KEY!r} has invalid header "
            f"{reader.fieldnames!r}; expected {list(_FIELDNAMES)!r}"
        )
    parsed: list[tuple[str, str]] = []
    for line_no, row in enumerate(reader, start=2):
        if None in row or any(value is None for value in row.values()):
            raise ValueError(
                f"CUSIP crosswalk overlay {OVERLAY_KEY!r} line {line_no} is truncated or malformed"
            )
        cusip = row["cusip"].strip()
        ticker = canonical_us_equity_ticker(row["ticker"])
        if not cusip or not ticker:
            raise ValueError(
                f"CUSIP crosswalk overlay {OVERLAY_KEY!r} line {line_no} has empty cusip or ticker"
            )
        parsed.append((cusip, ticker))
    if not parsed:
        raise ValueError(f"CUSIP crosswalk overlay {OVERLAY_KEY!r} contains header only (0 rows)")
    return parsed


def load_cusip_crosswalk(backend: StorageBackend | None = None) -> CusipCrosswalk:
    """Load the packaged crosswalk overlaid with ``crosswalk/nport_cusip_overlay.csv`` if present.

    Hand-verified packaged rows always win on CUSIP conflict; overlay tickers are normalized
    (``BRK.B`` -> ``BRK-B``) to match catalog ids. A genuinely absent overlay falls back to the
    packaged CSV, while a present but corrupt, empty, wrong-header, or truncated overlay raises
    ``ValueError``.
    """
    cusip_to_ticker, hand_verified = _load_packaged_rows()
    if backend is not None and backend.exists(OVERLAY_KEY):
        for cusip, ticker in _overlay_rows(backend.read_bytes(OVERLAY_KEY)):
            if cusip in hand_verified:
                continue
            cusip_to_ticker[cusip] = ticker
    return _build_crosswalk(cusip_to_ticker)


_PACKAGED_CROSSWALK: CusipCrosswalk = load_cusip_crosswalk()
_CUSIP_CROSSWALK: Mapping[str, str] = _PACKAGED_CROSSWALK.cusip_to_ticker
_TICKER_TO_CUSIPS: Mapping[str, frozenset[str]] = _PACKAGED_CROSSWALK.ticker_to_cusips


def resolve_cusip_to_instrument_id(cusip: str) -> str:
    """Resolve a CUSIP to a catalog-normalized ``us_equity:<TICKER>`` instrument_id.

    Raises
    ------
    KeyError
        The CUSIP is not present in the hand-verified crosswalk. Never
        silently dropped or fuzzy-matched by issuer name.
    """
    return _PACKAGED_CROSSWALK.resolve_cusip_to_instrument_id(cusip)


def resolve_ticker_to_cusips(ticker: str) -> frozenset[str]:
    """Resolve a bare catalog ticker to its crosswalk CUSIP row(s).

    Raises
    ------
    KeyError
        The ticker has zero rows in the crosswalk. Names the ``cli
        polygon-crosswalk`` enrichment step -- never silently dropped.
    """
    return _PACKAGED_CROSSWALK.resolve_ticker_to_cusips(ticker)
