"""Live venue declaration: the cross-check of a launch's declaration against the venue routes.

Pure: every input is an argument. The user declares WHICH venue and WHICH account a
live engine trades through; nothing here infers either from ``exchange``, an
instrument prefix or "the only account at the broker". The legacy ``exchange`` +
``broker_account_id`` pair is accepted as an explicit declaration only when both are
present and name a concrete venue; when both spellings are present they must agree.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from rivus.core.contracts.exchange import valid_exchanges
from rivus.core.contracts.execution_venue import resolve_live_execution_venue
from rivus.core.contracts.types import EligibleVenue
from rivus.core.contracts.venue.constant import VenueId
from rivus.core.contracts.venue.descriptor import require_venue_descriptors
from rivus.core.contracts.venue.errors import VenueDeclarationError
from rivus.core.contracts.venue.types import VenueDeclaration, VenueDeclarationReason
from rivus.core.infra.config.value_text import closed_set_text, redact
from rivus.core.market_data.backtest_exchange import PREFIX_ROUTED_EXCHANGE


def _declarable_values() -> tuple[VenueId, ...]:
    """The venue ids a live engine may declare, in registry order (the venue descriptors)."""
    return require_venue_descriptors().declarable()


def venue_id_for_exchange(exchange: str) -> VenueId | None:
    """The declarable venue a legacy ``exchange`` value names, ``None`` if it names none."""
    return require_venue_descriptors().declarable_for_exchange(exchange)


def declared_text(value: str | None) -> str | None:
    """A venue field as a launch reads it: ``None`` when absent or blank, else stripped."""
    if value is None:
        return None
    return value.strip() or None


def _require_agreement(
    explicit: VenueDeclaration,
    legacy_venue: VenueId | None,
    exchange_text: str | None,
    legacy_account: str | None,
    refuse: Callable[[VenueDeclarationReason, str], VenueDeclarationError],
) -> None:
    """Raise ``refuse(CONFLICTING_DECLARATION, ...)`` when a legacy spelling contradicts the
    explicit ``execution_venue`` / ``execution_account_id`` declaration."""
    if legacy_venue is not None and legacy_venue != explicit.venue_id:
        raise refuse(
            VenueDeclarationReason.CONFLICTING_DECLARATION,
            f"exchange {closed_set_text(exchange_text, valid_exchanges())} contradicts "
            "execution_venue "
            f"{explicit.venue_id!r}",
        )
    if (
        exchange_text is not None
        and legacy_venue is None
        and exchange_text != PREFIX_ROUTED_EXCHANGE
    ):
        raise refuse(
            VenueDeclarationReason.CONFLICTING_DECLARATION,
            f"exchange {closed_set_text(exchange_text, valid_exchanges())} names no declarable "
            "venue but "
            f"execution_venue {explicit.venue_id!r} was declared",
        )
    if legacy_account is not None and legacy_account != explicit.account_id:
        raise refuse(
            VenueDeclarationReason.CONFLICTING_DECLARATION,
            f"broker_account_id {redact(legacy_account)} contradicts execution_account_id "
            f"{redact(explicit.account_id)}",
        )


@dataclass(frozen=True)
class DeclaredVenueFields:
    """The four venue fields a live launch config states, as written (absent is ``None``)."""

    execution_venue: str | None
    execution_account_id: str | None
    exchange: str | None
    broker_account_id: str | None


def resolve_declared_venue(
    fields: DeclaredVenueFields,
    *,
    instruments: Sequence[str],
    eligible: Callable[[], tuple[EligibleVenue, ...]],
    fixed_account: Callable[[VenueId], str | None],
    declares_prediction_universe: bool = False,
) -> VenueDeclaration:
    """The declaration a live launch makes, or a typed refusal carrying ``eligible``.

    ``eligible`` produces the owner's list from the one eligibility function. It is
    called to build a refusal, and also when a fixed-account venue is declared without
    an account (to stamp its single fixed pair). That second use reads the
    list's providers: a read-only broker lookup for crypto managed venues;
    a prediction venue never reads a broker. A declaration that names its account never calls it.
    ``fixed_account`` is each venue provider's answer to "is there one fixed account,
    nothing for the user to choose" (``None`` when the account is the user's choice).
    """

    def refuse(reason: VenueDeclarationReason, message: str) -> VenueDeclarationError:
        return VenueDeclarationError(reason, message, eligible())

    def managed_account(venue_id: VenueId) -> str | None:
        """The venue's one fixed account when the owner's list offers exactly it, else ``None``."""
        fixed = fixed_account(venue_id)
        if fixed is None:
            return None
        pairs = [pair for pair in eligible() if pair.venue_id == venue_id]
        if len(pairs) == 1 and pairs[0].account_id == fixed:
            return fixed
        return None

    venue_text = declared_text(fields.execution_venue)
    account_text = declared_text(fields.execution_account_id)
    exchange_text = declared_text(fields.exchange)
    legacy_account = declared_text(fields.broker_account_id)

    explicit: VenueDeclaration | None = None
    if venue_text is not None:
        declarable = _declarable_values()
        if venue_text not in declarable:
            raise refuse(
                VenueDeclarationReason.UNKNOWN_VENUE,
                f"execution_venue {closed_set_text(venue_text, declarable)} is not one of "
                f"{list(declarable)}",
            )
        if account_text is None:
            account_text = managed_account(VenueId(venue_text))
        if account_text is None:
            raise refuse(
                VenueDeclarationReason.ACCOUNT_REQUIRED,
                f"execution_venue {closed_set_text(venue_text, declarable)} needs "
                "execution_account_id; no account is "
                "ever chosen for you",
            )
        explicit = VenueDeclaration(VenueId(venue_text), account_text)
    elif account_text is not None:
        raise refuse(
            VenueDeclarationReason.NO_DECLARATION,
            "execution_account_id was given without execution_venue",
        )

    legacy_venue = None if exchange_text is None else venue_id_for_exchange(exchange_text)
    declaration: VenueDeclaration
    if explicit is None:
        if legacy_venue is None:
            raise refuse(
                VenueDeclarationReason.NO_DECLARATION,
                "a live engine must declare execution_venue and execution_account_id; "
                f"exchange {closed_set_text(exchange_text, valid_exchanges())} / broker_account_id "
                "do not name a venue",
            )
        if legacy_account is None:
            legacy_account = managed_account(legacy_venue)
        if legacy_account is None:
            raise refuse(
                VenueDeclarationReason.ACCOUNT_REQUIRED,
                f"exchange {closed_set_text(exchange_text, valid_exchanges())} names a venue "
                "but no account was declared",
            )
        declaration = VenueDeclaration(legacy_venue, legacy_account)
    else:
        _require_agreement(explicit, legacy_venue, exchange_text, legacy_account, refuse)
        declaration = explicit
    route = require_venue_descriptors().route(declaration.venue_id)
    resolved = resolve_live_execution_venue(
        exchange=route.exchange,
        instruments=instruments,
        declares_prediction_universe=declares_prediction_universe,
    )
    if resolved is not route.execution_venue:
        raise refuse(
            VenueDeclarationReason.INSTRUMENT_VENUE_MISMATCH,
            f"the instruments route to {resolved!r}, not the declared venue "
            f"{declaration.venue_id!r} ({route.execution_venue!r})",
        )
    return declaration
