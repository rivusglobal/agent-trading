"""PredictionContractSpec — venue-agnostic identity for a prediction contract."""

import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Optional

from rivus.core.prediction_markets.contracts.types import LifeEndSource, PredictionContractSubtype

INTRADAY_UPDOWN_SLUG_RE = re.compile(
    r"^(?P<coin>[a-z0-9]+)-(?:updown|up-or-down)-(?P<duration>\d+)m-(?P<ts>\d+)$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class PredictionContractSpec:
    """Immutable identity of a prediction-market contract.

    Fields:
        instrument_id: V3 instrument ID, e.g. "<venue>:BTC-110K-20261231".
        venue: Source venue id (a venue descriptor id).
        condition_id: Venue-side condition / event identifier.
        yes_token_id: Token ID for the YES outcome.
        no_token_id: Token ID for the NO outcome.
        underlying: Asset symbol ("BTC", "ETH", ...).
        strike_usd: Strike price in USD (Decimal). ``None`` for non-threshold
            contracts such as ATH markets.
        expiry: Contract expiry, must be timezone-aware.
        contract_subtype: Logical subtype string, e.g. "threshold_above", "ath",
            or "generic_event".
        duration_minutes: For ``direction`` contracts — how many minutes the
            price-direction question covers (e.g. 5 for "up in 5 min?"). ``None``
            for subtypes where duration is not applicable.
        question / slug / event_url / outcome_labels / category / tags:
            Optional source metadata for generic event contracts; ``event_url`` is the
            venue's public page of the event.
        tick_size: Minimum CLOB price increment (Decimal). ``None`` unless
            captured at discovery time (currently only for ``direction``
            subtype contracts via ``load_intraday_direction_specs()``).
        neg_risk: Whether the CLOB market uses the neg-risk adapter. ``None``
            unless captured at discovery time (same scope as ``tick_size``).
        life_end: End of the tradeable life ``[market_start, life_end)`` when the venue's
            close, not Gamma's scheduled ``expiry``, bounds it; read through
            :func:`contract_life_end`. ``None`` exactly when ``life_end_source`` is
            ``GAMMA_END_DATE`` (the life ends at ``expiry``). Set, and never before
            ``expiry``, for ``VENUE_CLOSED_TIME``: a resolved generic event whose venue
            ``closedTime`` is after Gamma's ``endDate`` or whose ``endDate`` is absent.
            ``expiry`` itself is never rewritten.
        life_end_source: Evidence behind the life end (:class:`LifeEndSource`).
    """

    instrument_id: str
    venue: str
    condition_id: str
    yes_token_id: str
    no_token_id: str
    underlying: str
    strike_usd: Optional[Decimal]
    expiry: datetime
    contract_subtype: str
    duration_minutes: Optional[int] = None
    market_start: datetime = datetime(1970, 1, 1, tzinfo=timezone.utc)
    question: Optional[str] = None
    slug: Optional[str] = None
    event_url: Optional[str] = None
    outcome_labels: tuple[str, ...] = ()
    category: Optional[str] = None
    tags: tuple[str, ...] = ()
    liquidity_usd: Optional[Decimal] = None
    volume_usd: Optional[Decimal] = None
    tick_size: Optional[Decimal] = None
    neg_risk: Optional[bool] = None
    life_end: Optional[datetime] = None
    life_end_source: LifeEndSource = LifeEndSource.GAMMA_END_DATE

    def __post_init__(self) -> None:
        if self.expiry.tzinfo is None:
            raise ValueError("expiry must be timezone-aware")
        # ``bool`` is a subclass of ``int``; reject both ints and floats.
        if self.strike_usd is not None and not isinstance(self.strike_usd, Decimal):
            raise TypeError("strike_usd must be Decimal or None")
        if self.liquidity_usd is not None and not isinstance(self.liquidity_usd, Decimal):
            raise TypeError("liquidity_usd must be Decimal or None")
        if self.volume_usd is not None and not isinstance(self.volume_usd, Decimal):
            raise TypeError("volume_usd must be Decimal or None")
        if self.market_start.tzinfo is None:
            raise ValueError("market_start must be timezone-aware")
        if self.tick_size is not None:
            if not isinstance(self.tick_size, Decimal):
                raise TypeError("tick_size must be Decimal or None")
            if self.tick_size.is_nan() or not self.tick_size.is_finite():
                raise ValueError(f"tick_size must be finite, got {self.tick_size!r}")
            if self.tick_size <= Decimal("0"):
                raise ValueError(f"tick_size must be > 0, got {self.tick_size!r}")
        if self.neg_risk is not None and not isinstance(self.neg_risk, bool):
            raise TypeError("neg_risk must be bool or None")
        _validate_life_end(self.life_end_source, self.life_end, self.expiry)


def _validate_life_end(
    source: LifeEndSource, life_end: Optional[datetime], expiry: datetime
) -> None:
    if source is LifeEndSource.GAMMA_END_DATE:
        if life_end is not None:
            raise ValueError("a GAMMA_END_DATE contract carries no life_end")
    elif life_end is None:
        raise ValueError(f"life_end_source {source} requires a life_end")
    elif life_end.tzinfo is None:
        raise ValueError("life_end must be timezone-aware")
    elif life_end < expiry:
        raise ValueError(f"life_end {life_end} is before expiry {expiry}")


def direction_window_start(expiry: datetime, duration_minutes: int) -> datetime:
    """Coherent window start for a rotating direction contract: ``expiry -
    duration_minutes``, since Gamma's ``startDate`` is hours early. Never re-derive it
    inline.
    """
    if duration_minutes <= 0:
        raise ValueError(
            f"direction_window_start requires positive duration_minutes, got {duration_minutes!r}"
        )
    return expiry - timedelta(minutes=duration_minutes)


def contract_life_end(spec: "PredictionContractSpec") -> datetime:
    """End of the contract's tradeable life: the ONE read of the window end.

    Backtest windows, liveness, fetch bounds and eviction read this, never ``spec.expiry``, which
    Gamma can leave stale or null.
    """
    return spec.expiry if spec.life_end is None else spec.life_end


def is_intraday_updown_slug(slug: Optional[str]) -> bool:
    """True when ``slug`` matches a fixed-cadence rolling crypto up/down market slug."""
    return slug is not None and INTRADAY_UPDOWN_SLUG_RE.fullmatch(slug) is not None


def is_rolling_direction_contract(spec: "PredictionContractSpec") -> bool:
    """True when ``spec`` is a fixed-cadence rolling intraday direction contract."""
    return (
        spec.contract_subtype == PredictionContractSubtype.DIRECTION
        and spec.duration_minutes is not None
        and spec.duration_minutes > 0
    )


def contract_effective_window_start(spec: "PredictionContractSpec") -> datetime:
    """Effective real-history window start: ``max(market_start, direction_window_start)`` for
    a rolling DIRECTION contract, else ``market_start``.

    Shared by realtime seed/warmup and gap recovery; do not re-derive inline.
    """
    market_start = spec.market_start
    if is_rolling_direction_contract(spec):
        assert spec.duration_minutes is not None
        return max(market_start, direction_window_start(spec.expiry, spec.duration_minutes))
    return market_start
