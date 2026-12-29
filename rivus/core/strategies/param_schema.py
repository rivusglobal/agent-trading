"""The ``strategy_params`` boundary between engine config and a strategy constructor.

``strategy_params`` travels from a strategy's registered record (or a backtest
job's ``config_overrides``) into :attr:`RivusConfig.strategy_params`, and from there
into the strategy constructor as ``**kwargs``. The constructor signature IS the
strategy's declared parameter schema: a key it does not
declare is a typo, and letting it through as a silently-dropped no-op makes a
typo'd tuning sweep look like a run that changed nothing.

So a key the constructor does not declare is REJECTED here, naming the key and
the accepted parameters — except for the engine-owned keys below, which are
stripped before construction. They are engine-owned in one of three ways:

* an engine config field (:data:`~rivus.core.infra.config.fields.KNOWN_CONFIG_FIELDS`
  plus the retired fields a legacy config still carries). The registration
  convention actively puts several of these in ``default_params``
  (``fees_bps``, ``prediction_universes``, ``reference_instruments``,
  ``primary_frequency``, ``bar_frequencies``), and ``rivus.application.strategies.registry.service``
  partitions them into ``config_params`` on the read path; a config path that
  plants one here anyway must not crash-loop the engine;
* a key the engine itself reads out of ``strategy_params`` for a non-constructor
  purpose — ``reference_instrument_id``/``reference_frequency`` (fetch
  resolution), ``frequency``/``grid`` (the replay cadence gate),
  ``venue_execution_specs``/``execution_owner``/``signal_delivery``/
  ``rotating_polymarket_prefix`` (execution routing), ``funding_blend_weight``
  (funding closure), the ML model identity, the NBA session keys, and so on;
* record metadata or a retired-platform key a writer stores in the same dict
  (``strategy_spec_path``, ``config_version``, ...).
"""

from __future__ import annotations

import difflib
import inspect
import logging
from collections.abc import MutableMapping
from typing import Any, Final, Protocol

from rivus.core.infra.config.fields import KNOWN_CONFIG_FIELDS, RETIRED_CONFIG_FIELDS


# ``__init__`` a ``typing.Protocol`` subclass inherits when it defines none.
class _InitlessProtocol(Protocol):
    pass


_PROTOCOL_NO_INIT: Final = _InitlessProtocol.__init__

# Session-level keys the NBA data client reads out of ``strategy_params``; they are never
# constructor params. ``real_execution`` and ``poly_token_confirmation`` are retired (nothing
# reads them) and stay listed so a stored config that carries one still launches.
_SESSION_PARAM_NAMES: Final[frozenset[str]] = frozenset(
    {
        "poll_interval_s",
        "home_tricode",
        "away_tricode",
        "game_type",
        "real_execution",
        "frequency_seconds",
        "poly_token_confirmation",
        "nba_feed_game_types",
    }
)

# Every other key the engine (or the product/worker config builder) reads out of
# ``strategy_params`` for a non-constructor purpose. Kept in lockstep with the
# real readers by ``tests/v3/test_strategy_param_schema.py``, which derives this
# list from the source instead of trusting the copy.
_ENGINE_READ_PARAM_NAMES: Final[frozenset[str]] = frozenset(
    {
        # fetch resolution (rivus/application/market_data/catalog/fetch_resolution.py)
        "instruments",
        "instrument_id",
        "reference_instrument_id",
        "reference_frequency",
        # the exact-name registry in the same module (`_STRATEGY_PARAM_INSTRUMENT_KEYS`)
        "btc_ref_instrument",
        "btc_regime_instrument",
        # replay cadence gate (rivus/application/backtesting/backtest/executor.py)
        "frequency",
        "grid",
        # funding closure (rivus/core/backtesting/funding_requirements.py)
        "funding_blend_weight",
        "funding_dispersion_gate_enabled",
        "sub_strategy_configs",
        # execution routing (rivus/application/trading/realtime/runner.py)
        "execution_owner",
        "signal_delivery",
        "venue_execution_specs",
        # wallet-positions snapshots, produced by engine_wallet_positions_producers.py
        # under rivus/core/market_data/fields/ingestion/
        "positions_wallets",
        "rotating_polymarket_prefix",
        # ML identity + walk-forward folds (closure/model_requirement.py, materialize.py)
        "user_id",
        "worldview_id",
        "model_version",
        "label_type",
        "training_job_id",
        "rebalance_bars",
    }
)

# Worldview period keys in the registry's ``CONFIG_PARAM_KEYS`` that are not
# ``RivusConfig`` fields. ``rivus.application.strategies.registry.service`` routes them to
# ``config_params``, and the backtest override resolver reads them at the top
# level, so a stored variant that carries one in params must not fail here
# (``tests/v3/test_strategy_param_schema.py`` pins this set against
# ``CONFIG_PARAM_KEYS``).
_WORLDVIEW_CONFIG_PARAM_NAMES: Final[frozenset[str]] = frozenset({"start_date", "end_date"})

# Registry-record metadata that shares the params dict but is never a constructor
# kwarg (``config_version`` ships inside legacy strategy params, see
# tests/rivus_unit/test_catalog_variant_config_fees.py). ``alpha_ids`` is the provenance the
# from-alphas create path records beside an alpha-blend wrapper whose source already
# bakes those alphas in (its constructor declares no parameters); the strategy list reads it.
# A strategy whose constructor declares ``alpha_ids`` still receives it (declared wins).
_RECORD_METADATA_PARAM_NAMES: Final[frozenset[str]] = frozenset(
    {"description", "research_doc", "strategy_spec_path", "config_version", "alpha_ids"}
)

# Engine config keys that a legacy stored config may still carry nested in
# ``strategy_params``. ``sandbox`` was a ``RivusConfig`` field until it was deleted:
# (legacy configs load with the key silently dropped); it is retired, not a
# strategy parameter.
_RETIRED_ENGINE_PARAM_NAMES: Final[frozenset[str]] = RETIRED_CONFIG_FIELDS | frozenset({"sandbox"})

# Engine-owned keys: present in strategy_params, never passed to a constructor.
ENGINE_OWNED_STRATEGY_PARAM_NAMES: Final[frozenset[str]] = (
    KNOWN_CONFIG_FIELDS
    | _RETIRED_ENGINE_PARAM_NAMES
    | _WORLDVIEW_CONFIG_PARAM_NAMES
    | _SESSION_PARAM_NAMES
    | _ENGINE_READ_PARAM_NAMES
    | _RECORD_METADATA_PARAM_NAMES
)


# Sizing and fill knobs no path lifts out of ``strategy_params`` (the registry lifts only its
# ``CONFIG_PARAM_KEYS`` before the runner). Nested here they configure nothing, so a run would
# silently keep the engine default (a88397a8's no-op ``max_position_usd``). ``max_position_usd``
# and ``limits`` are in ``CONFIG_PARAM_KEYS`` and still belong here: a copy nested in
# ``strategy_params`` is not the lifted top-level value.
_UNLIFTED_SIZING_KNOB_NAMES: Final[frozenset[str]] = frozenset(
    {
        "max_position_pct",
        "max_position_usd",
        "limits",
        "fill_volume_basis",
        "limit_fill_policy",
        "partial_remainder_policy",
        "order_sizing_mark",
        "max_participation_rate",
        "max_participation_rate_by_prefix",
        "thin_bar_min_volume",
        "stop_fill_model",
        "fee_model",
        "fee_model_by_prefix",
        "slippage_bps_by_prefix",
        "fill_timeout_seconds",
    }
)


def _schema_field_names(prefix: str) -> frozenset[str]:
    """Config-schema fields whose names start with ``prefix``. Not a hand-typed list."""
    return frozenset(name for name in KNOWN_CONFIG_FIELDS if name.startswith(prefix))


# The NBA venue coverage floor and benchmark instrument are top-level engine config keys.
# Named here, not schema-derived, so a nested copy is rejected instead of being stripped.
_UNLIFTED_VENUE_FLOOR_NAMES: Final[frozenset[str]] = frozenset(
    {"nba_venue_coverage_min_share", "benchmark_instrument"}
)

# Every unlifted engine config key. ``feed_silence_*`` comes from the schema, so a new silence
# knob is rejected without being typed into this module.
UNLIFTED_ENGINE_CONFIG_PARAM_NAMES: Final[frozenset[str]] = (
    _UNLIFTED_SIZING_KNOB_NAMES | _UNLIFTED_VENUE_FLOOR_NAMES | _schema_field_names("feed_silence_")
)

logger = logging.getLogger(__name__)


class UnknownStrategyParamError(ValueError):
    """A ``strategy_params`` key the strategy constructor does not declare.

    Raised instead of silently dropping the key, so a mistyped tuning knob cannot
    produce a run that quietly ignores it.
    """


def constructor_signature(strategy_cls: type[Any]) -> inspect.Signature:
    """The truthful ``__init__`` signature of ``strategy_cls``."""
    init = strategy_cls.__init__
    if init is object.__init__ or init is _PROTOCOL_NO_INIT:
        return inspect.Signature()
    return inspect.signature(init)


def declared_constructor_param_names(strategy_cls: type[Any]) -> tuple[frozenset[str], bool]:
    """``(declared names, accepts_kwargs)`` for ``strategy_cls.__init__``."""
    sig = constructor_signature(strategy_cls)
    accepts_kwargs = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    return frozenset(name for name in sig.parameters if name != "self"), accepts_kwargs


def _did_you_mean(unknown: list[str], declared: frozenset[str]) -> str:
    guesses = {
        key: difflib.get_close_matches(key, sorted(declared), n=1, cutoff=0.75) for key in unknown
    }
    hints = [f"{key} -> {matches[0]!r}" for key, matches in guesses.items() if matches]
    return f" Did you mean: {'; '.join(hints)}?" if hints else ""


def strip_engine_owned_strategy_params(
    params: MutableMapping[str, object],
    strategy_cls: type[Any],
    *,
    strategy_name: str,
) -> None:
    """Drop engine-owned keys from ``params`` in place; reject every other unknown key.

    A class declaring ``**kwargs`` absorbs every key itself, so nothing is stripped or
    rejected for it. Raises :class:`UnknownStrategyParamError` (leaving ``params``
    untouched) naming the offending keys, the accepted constructor parameters, and the
    closest declared name.
    """
    declared, accepts_kwargs = declared_constructor_param_names(strategy_cls)
    if accepts_kwargs:
        return
    owned = ENGINE_OWNED_STRATEGY_PARAM_NAMES
    unknown = sorted(key for key in params if key not in declared and key not in owned)
    unlifted = sorted(
        key for key in params if key not in declared and key in UNLIFTED_ENGINE_CONFIG_PARAM_NAMES
    )
    if unlifted:
        raise UnknownStrategyParamError(
            f"strategy {strategy_name!r} ({strategy_cls.__name__}): engine config key(s) "
            f"{unlifted} are nested in strategy_params, where nothing applies them, so the run "
            f"would silently use the engine default. Set them at the top level of the run "
            f"config (config_overrides), not inside strategy_params."
        )
    if unknown:
        raise UnknownStrategyParamError(
            f"strategy {strategy_name!r} ({strategy_cls.__name__}) does not accept "
            f"strategy_params key(s) {unknown}: they are neither parameters of its "
            f"__init__ nor engine-owned keys. Accepted strategy parameters: "
            f"{sorted(declared)}.{_did_you_mean(unknown, declared)}"
        )
    dropped = [key for key in params if key not in declared]
    config_dropped = sorted(
        key for key in dropped if key in KNOWN_CONFIG_FIELDS or key in _RETIRED_ENGINE_PARAM_NAMES
    )
    if config_dropped:  # record metadata and session keys are expected; config keys are not
        logger.warning(
            "engine_config_params_stripped_from_strategy_params",
            extra={"strategy_name": strategy_name, "stripped_keys": config_dropped},
        )
    for key in dropped:
        params.pop(key)
