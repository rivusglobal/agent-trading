"""Resolve which pre-trade market-rule policy a run uses.

* declared ``"a_share"`` -> ``a_share`` (source ``declared``);
* declared ``"none"`` on an all-A-share universe -> ``none``, an explicit opt-out
  (source ``declared_opt_out``; logged and stamped on the run so audits see it);
* declared ``"none"`` elsewhere -> ``none`` (source ``declared``);
* undeclared, every traded instrument A-share -> ``a_share`` (source ``auto_a_share``);
* undeclared, no A-share instrument -> ``none`` (source ``default``; nothing is stamped, so
  a non-A-share config and result stay byte-identical);
* instruments of more than one currency (A-share and anything else included) -> refused.

An unknown policy name is refused here and in ``RivusConfig.validate`` and at ``run_backtest``
submission, instead of failing minutes later inside ``EngineConfig``.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, MutableMapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from rivus.core.contracts.venue.descriptor import require_venue_descriptors
from rivus.core.infra.config.value_text import closed_set_text
from rivus.core.infra.storage.block_field import optional_stored_text, stored_list
from rivus.core.market_data.bars.sources.us_equity_bar_source import (
    GENERIC_US_EQUITY_PREFIX,
    us_equity_instrument_prefixes,
)
from rivus.core.market_data.clients.constant import A_SHARE_SUFFIXES
from rivus.core.market_data.clients.symbology import ASHARE_VENUE
from rivus.core.trading.engine.config import VALID_MARKET_RULE_POLICIES
from rivus.core.trading.execution.settlement_currency import require_one_currency

if TYPE_CHECKING:
    from rivus.core.infra.config.rivus_config import RivusConfig

logger = logging.getLogger(__name__)

A_SHARE_MARKET_RULE_POLICY: Final[str] = "a_share"
NO_MARKET_RULE_POLICY: Final[str] = "none"

MARKET_RULE_POLICY_KEY: Final[str] = "market_rule_policy"
MARKET_RULE_POLICY_SOURCE_KEY: Final[str] = "market_rule_policy_source"
# Result-summary block of an A-share run: MARKET fills refused as limit-locked, by reason.
A_SHARE_LIMIT_LOCK_SKIPS_KEY: Final[str] = "a_share_limit_lock_skips"

SOURCE_DECLARED: Final[str] = "declared"
SOURCE_DECLARED_OPT_OUT: Final[str] = "declared_opt_out"
SOURCE_AUTO_A_SHARE: Final[str] = "auto_a_share"
SOURCE_DEFAULT: Final[str] = "default"
# Sources stamped on the config/result. ``declared`` and ``default`` are not stamped: they
# change nothing about today's configs, so stamping them would change every stored hash.
STAMPED_SOURCES: Final[tuple[str, ...]] = (SOURCE_AUTO_A_SHARE, SOURCE_DECLARED_OPT_OUT)


@dataclass(frozen=True)
class MarketRulePolicyResolution:
    """The policy a run uses and why."""

    policy: str
    source: str


def is_a_share_instrument(instrument_id: str) -> bool:
    """True for the A-share fetch prefix or an ``.SH``/``.SZ``/``.BJ`` feed code."""
    prefix, sep, feedcode = instrument_id.partition(":")
    if sep and prefix == ASHARE_VENUE:
        return True
    code = feedcode if sep else instrument_id
    return code.rsplit(":", 1)[-1].upper().endswith(A_SHARE_SUFFIXES)


def is_us_equity_instrument(instrument_id: str) -> bool:
    """True for a prefixed US-equity fetch id (``us_equity:``, ``alpaca_equity:``, etc.)."""
    prefix, sep, _feedcode = instrument_id.partition(":")
    if not sep:
        return False
    return prefix == GENERIC_US_EQUITY_PREFIX or prefix in us_equity_instrument_prefixes()


def default_allow_short_for_instruments(instrument_ids: Sequence[str]) -> bool:
    """Default ``allow_short`` for a resolved instrument universe.

    A-share universes are always long-only by default. US-equity universes derive their default
    from ``VenueDescriptorRegistry.us_equity_supports_short()`` (False for Robinhood/Alpaca)
    rather than duplicating a broker list. Crypto perps, binary venues, and other universes
    keep ``True`` unchanged.
    """
    if not instrument_ids:
        return True
    if all(is_a_share_instrument(i) for i in instrument_ids):
        return False
    if all(is_us_equity_instrument(i) or is_a_share_instrument(i) for i in instrument_ids):
        return require_venue_descriptors().us_equity_supports_short()
    return True


def validate_market_rule_policy_name(policy: object) -> str:
    """Return ``policy`` when it is a known policy name, else raise ``ValueError``."""
    if not isinstance(policy, str) or policy not in VALID_MARKET_RULE_POLICIES:
        # Caller text: shown only when it is a known name, otherwise redacted.
        shown = closed_set_text(policy, VALID_MARKET_RULE_POLICIES)
        raise ValueError(
            f"market_rule_policy {shown} is not valid. "
            f"Valid policies: {list(VALID_MARKET_RULE_POLICIES)}"
        )
    return policy


def resolve_market_rule_policy(
    declared: str | None, instrument_ids: Sequence[str]
) -> MarketRulePolicyResolution:
    """Resolve the run's policy from the declared value (``None`` = undeclared)."""
    require_one_currency(instrument_ids)
    a_share = bool(instrument_ids) and all(is_a_share_instrument(i) for i in instrument_ids)
    if declared is not None:
        policy = validate_market_rule_policy_name(declared)
        if policy == NO_MARKET_RULE_POLICY and a_share:
            return MarketRulePolicyResolution(policy, SOURCE_DECLARED_OPT_OUT)
        return MarketRulePolicyResolution(policy, SOURCE_DECLARED)
    if a_share:
        return MarketRulePolicyResolution(A_SHARE_MARKET_RULE_POLICY, SOURCE_AUTO_A_SHARE)
    return MarketRulePolicyResolution(NO_MARKET_RULE_POLICY, SOURCE_DEFAULT)


def apply_market_rule_policy_resolution(config: MutableMapping[str, object]) -> None:
    """Resolve and write the policy into a worker-built config dict, in place.

    Call once ``instruments`` are fetch ids.
    """
    config.pop(MARKET_RULE_POLICY_SOURCE_KEY, None)  # the worker alone owns this stamp
    declared = optional_stored_text(config.get(MARKET_RULE_POLICY_KEY))
    if MARKET_RULE_POLICY_KEY in config and declared is None:
        raise ValueError("market_rule_policy must be a policy name, got None")
    instruments = [str(i) for i in stored_list(config.get("instruments") or [])]
    resolution = resolve_market_rule_policy(declared, instruments)
    if resolution.source not in STAMPED_SOURCES:
        return
    config[MARKET_RULE_POLICY_KEY] = resolution.policy
    config[MARKET_RULE_POLICY_SOURCE_KEY] = resolution.source
    if resolution.source == SOURCE_DECLARED_OPT_OUT:
        logger.warning(
            "market_rule_policy_opt_out: an A-share run declared market_rule_policy='none'; "
            "T+1, 100-share lots and price bands are NOT modelled",
            extra={"instrument_count": len(instruments), "instruments": instruments[:10]},
        )
    else:
        logger.info(
            "market_rule_policy_auto_a_share",
            extra={"instrument_count": len(instruments)},
        )


def market_rule_policy_summary_fields(config: RivusConfig) -> Mapping[str, str]:
    """Result-summary stamp: the policy and why, for every run under a market-rule policy."""
    source = config.market_rule_policy_source
    if source is None:
        if config.market_rule_policy == NO_MARKET_RULE_POLICY:
            return {}
        source = SOURCE_DECLARED
    return {
        MARKET_RULE_POLICY_KEY: str(config.market_rule_policy),
        MARKET_RULE_POLICY_SOURCE_KEY: str(source),
    }
