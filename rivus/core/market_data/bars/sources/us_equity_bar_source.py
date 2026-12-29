"""US equity bar-source selection for source-backed historical hydration.

The closed set of sources is installed data (:func:`set_us_equity_bar_sources`, from
``rivus.entry.compose.compose``): a source is an opaque id equal
to its
instrument-id prefix, and the framework asks the installed declarations about it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum
from typing import Final, Mapping, NewType, Sequence

from rivus.core.infra.process.state import ProcessCache

USEquityBarFetchSource = NewType("USEquityBarFetchSource", str)

YFINANCE_EQUITY: Final[USEquityBarFetchSource] = USEquityBarFetchSource("yfinance_equity")
TIINGO_IEX: Final[USEquityBarFetchSource] = USEquityBarFetchSource("tiingo_iex")

TWELVE_DATA_EQUITY: Final[USEquityBarFetchSource] = USEquityBarFetchSource("twelve_data_equity")
POLYGON_EQUITY: Final[USEquityBarFetchSource] = USEquityBarFetchSource("polygon_equity")
MASSIVE_EQUITY: Final[USEquityBarFetchSource] = USEquityBarFetchSource("massive_equity")

# Tiingo commercial plan intraday pagination: intraday reads chunk into <=10,000-row
# spans (1,400 days at 1h), drop intraday rows lacking a published daily split factor, restate
# stored intraday US-equity bars on split re-basis, and enable the mark-gated ``tiingo_bars`` job.
TIINGO_PAID_PLAN_CONFIRMED: Final[bool] = True

# A US ticker: letters and digits, with "." or "-" between them (BRK.B, BAC-P-L).
US_EQUITY_SYMBOL: Final = re.compile(r"(?=.{1,15}\Z)[A-Za-z0-9]+([.-][A-Za-z0-9]+)*")


class CredentialGate(StrEnum):
    """What a source's missing credential means to a fan-out over the sources."""

    GATED = "gated"  # a real adapter ops provisions: missing is a real fault
    UNGATED = "ungated"  # provisioned infrastructure ops chose not to configure: tolerated
    UNIMPLEMENTED = "unimplemented"  # no provisioning path exists: tolerated


@dataclass(frozen=True)
class USEquityBarSourceDeclaration:
    """One source and where it stands in the live-backfill fan-out (declaration order)."""

    source: USEquityBarFetchSource
    credential_gate: CredentialGate
    unsupported_frequencies: frozenset[str] = frozenset()


_declarations: tuple[USEquityBarSourceDeclaration, ...] | None = None
_prefixes_cache: ProcessCache[tuple[USEquityBarSourceDeclaration, ...], frozenset[str]] = (
    ProcessCache("rivus.core.market_data.bars.sources.us_equity_bar_source._prefixes_cache")
)


def set_us_equity_bar_sources(declarations: tuple[USEquityBarSourceDeclaration, ...]) -> None:
    """Install the process's US equity bar sources, in live-backfill order."""
    global _declarations
    _declarations = declarations
    _prefixes_cache.clear()
    _prefixes_cache[declarations] = frozenset(d.source for d in declarations)


def require_us_equity_bar_sources() -> tuple[USEquityBarSourceDeclaration, ...]:
    """The installed declarations; raises when this process never installed them."""
    if _declarations is None:
        raise RuntimeError(
            "US equity bar sources are not installed; "
            "the program's start-up code must install them "
            "(rivus.adapters.local.bootstrap.compose_local does)"
        )
    return _declarations


# Vendor-agnostic instrument prefix: ``us_equity:SYM`` holds no vendor claim (bars are stored
# under the vendor that served them), unlike a vendor pin such as ``tiingo_iex:SYM``.
GENERIC_US_EQUITY_PREFIX: Final[str] = "us_equity"


def us_equity_live_backfill_source_order(
    frequency: str | None = None,
) -> tuple[USEquityBarFetchSource, ...]:
    return tuple(
        d.source
        for d in require_us_equity_bar_sources()
        if frequency is None or frequency not in d.unsupported_frequencies
    )


def us_equity_instrument_prefixes() -> frozenset[str]:
    """The instrument-id prefixes of the concrete sources (each source's value is its prefix)."""
    declarations = require_us_equity_bar_sources()
    cached = _prefixes_cache.get(declarations)
    if cached is not None:
        return cached
    prefixes = frozenset(d.source for d in declarations)
    _prefixes_cache[declarations] = prefixes
    return prefixes


def us_equity_source_by_prefix() -> dict[str, USEquityBarFetchSource]:
    return {source: source for source in us_equity_live_backfill_source_order()}


def us_equity_bar_fetch_source(text: str) -> USEquityBarFetchSource:
    """``text`` as an installed source id; raises ``ValueError`` for any other."""
    if text not in us_equity_instrument_prefixes():
        raise ValueError(f"{text!r} is not a US equity bar fetch source")
    return USEquityBarFetchSource(text)


def generic_us_equity_vendor_ids(symbol: str, *, frequency: str | None = None) -> tuple[str, ...]:
    """The vendor-pinned ids a LIVE fetch of generic ``us_equity:<symbol>`` fans out over, in
    live-backfill order. The one place this expansion is written."""
    return tuple(f"{source}:{symbol}" for source in us_equity_live_backfill_source_order(frequency))


@dataclass(frozen=True)
class USEquityBarSourceCredentials:
    """Explicit credentials of the concrete US equity bar sources, by field name
    (``<vendor>_key``, ``<vendor>_secret``). An absent field is an unconfigured credential."""

    fields: Mapping[str, str]

    def get(self, name: str) -> str | None:
        return self.fields.get(name)


def resolve_us_equity_bar_fetch_sources(
    instruments: Sequence[str],
    configured_source: str,
    source_by_instrument: Mapping[str, str] | None = None,
) -> frozenset[USEquityBarFetchSource]:
    """Resolve the US equity bar source set for a group of instruments."""
    source_map = resolve_us_equity_bar_fetch_source_map(
        instruments,
        configured_source,
        source_by_instrument=source_by_instrument,
    )
    return frozenset(source_map.values())


def _explicit_us_equity_source(
    raw_source: str, instrument_id: str, inferred_source: USEquityBarFetchSource
) -> USEquityBarFetchSource:
    if raw_source == "auto":
        return inferred_source
    if raw_source not in us_equity_instrument_prefixes():
        raise ValueError(
            f"Unsupported US equity bar fetch source {raw_source!r} "
            f"for {instrument_id!r}. "
            f"Valid values: {sorted(us_equity_instrument_prefixes() | {'auto'})}"
        )
    return us_equity_bar_fetch_source(raw_source)


def resolve_us_equity_bar_fetch_source_map(
    instruments: Sequence[str],
    configured_source: str,
    source_by_instrument: Mapping[str, str] | None = None,
) -> dict[str, USEquityBarFetchSource]:
    """Resolve each prefixed US equity instrument to its matching source."""
    configured = str(configured_source).strip().lower()
    if not configured:
        raise ValueError("US equity bar fetch requires a configured source value")
    if configured != "auto" and configured not in us_equity_instrument_prefixes():
        raise ValueError(
            f"Unsupported US equity bar fetch source {configured_source!r}. "
            f"Valid values: {sorted(us_equity_instrument_prefixes() | {'auto'})}"
        )

    explicit_sources = source_by_instrument if source_by_instrument is not None else {}
    source_map: dict[str, USEquityBarFetchSource] = {}
    for instrument_id in instruments:
        prefix, separator, _feedcode = instrument_id.partition(":")
        if not separator:
            raise ValueError(
                f"US equity bar fetch requires prefixed instruments; "
                f"got unprefixed instrument {instrument_id!r}"
            )
        if prefix not in us_equity_source_by_prefix():
            raise ValueError(
                "Unsupported US equity instrument prefix for source-backed bar fetch: "
                f"{prefix!r}. Supported prefixes: {sorted(us_equity_instrument_prefixes())}"
            )

        inferred_source = us_equity_source_by_prefix()[prefix]
        if instrument_id in explicit_sources:
            resolved_source = _explicit_us_equity_source(
                str(explicit_sources[instrument_id]).strip().lower(),
                instrument_id,
                inferred_source,
            )
        elif configured == "auto":
            resolved_source = inferred_source
        else:
            resolved_source = us_equity_bar_fetch_source(configured)

        if resolved_source != inferred_source:
            raise ValueError(
                f"US equity bar fetch source {resolved_source!r} does not match "
                f"instrument prefix {prefix!r} for {instrument_id!r}"
            )
        source_map[instrument_id] = resolved_source

    if not source_map:
        raise ValueError("source-backed US equity bar fetch requires at least one instrument")
    return source_map


def resolve_us_equity_bar_fetch_source(
    instruments: Sequence[str],
    configured_source: str,
) -> USEquityBarFetchSource:
    """Resolve the US equity bar source for single-source compatibility callers."""
    sources = resolve_us_equity_bar_fetch_sources(instruments, configured_source)
    if len(sources) == 1:
        return next(iter(sources))
    raise ValueError(
        "Cannot collapse multiple per-instrument US equity bar sources into one "
        f"source: {sorted(source for source in sources)}"
    )
