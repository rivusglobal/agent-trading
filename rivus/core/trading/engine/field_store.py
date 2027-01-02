"""Build the engine-owned :class:`FieldStore`.

Roots are chosen by field OWNERSHIP, never cadence (``funding_rate`` has cadence EVENT but is
durable ingested data):

- built-in BAR fields: in memory from sealed bars, no disk root;
- external ingestion fields: the canonical durable fields root shared across runs, NEVER per
  run;
- gamestate EVENT fields (explicit ``event_field_names``): a run-unique uuid4
  ``event_root``, retention-bounded, so sessions never read a prior game's parquets.

Engine-stop cleanup removes ONLY ``event_root``. Imports are function-local to avoid the
fields -> features -> engine cycle.
"""

from __future__ import annotations

import logging
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Mapping

from rivus.core.market_data.catalog.field_store import builtin_bar_field_definitions
from rivus.core.market_data.fields.constant import FIELDS_DIRNAME, RIVUS_DATABASE_DIRNAME
from rivus.core.market_data.fields.field.freshness_policy import freshness_policy_for
from rivus.core.market_data.fields.field.series_writer import FieldObservationBuffer
from rivus.core.market_data.fields.field.store import (
    FieldSeriesPolicy,
    FieldStore,
    FieldStoreLocation,
)
from rivus.core.market_data.fields.types import CarryRoute
from rivus.core.market_data.paths import get_rivus_database_dir
from rivus.core.prediction_markets.game_market.gamestate_fields import (
    sports_gamestate_field_definitions,
)
from rivus.core.prediction_markets.game_market.nba_gamestate_fields import (
    gamestate_field_definitions,
)

if TYPE_CHECKING:
    from rivus.core.market_data.bars.bar_builder import Bar
    from rivus.core.market_data.catalog.field_definition import FieldDefinition
    from rivus.core.market_data.fields.field.store import (
        FieldStore,
    )

logger = logging.getLogger(__name__)

# Retention bound (observations kept per EVENT field series) for the engine-owned
# live store. A game emits a few thousand PBP events; 20k per field covers a full
# game plus overtime while keeping the live parquet series bounded across a
# multi-game session. Matches the paper engine's former constant.
ENGINE_FIELD_RETENTION = 20_000

# Root subdirectory (under the fields root) that holds every engine-owned live
# field store, one uuid4-named directory per engine instance.
_ENGINE_STORE_SUBDIR = "_engine_live"


def build_engine_field_store(
    historical_bars: Dict[str, Dict[str, "List[Bar]"]],
    *,
    effective_fields: Mapping[str, "FieldDefinition"],
    inline_live_field_names: frozenset[str] = frozenset(),
    retention: int = ENGINE_FIELD_RETENTION,
    observation_buffer: FieldObservationBuffer | None = None,
) -> "tuple[FieldStore, Path]":
    """Construct the engine-owned :class:`FieldStore` and return it with its root.

    Parameters
    ----------
    historical_bars:
        The engine's live ``{instrument_id: {frequency: [Bar, ...]}}`` cache. The
        built-in BAR fields read the most-recent bars from this reference (no
        copy), so a field read reflects the bars the engine has sealed so far.
    effective_fields:
        The definitions of the run's DECLARED external fields (the strategy's own
        ``required_fields``), resolved by the caller. Exactly these are registered — no more,
        no less. Empty registers NO external fields: the store then holds only the
        built-in BAR fields and gamestate EVENT fields, matching the
        "absent ⇒ bars-only" contract. There is deliberately no "register all"
        fallback — the declared set is the single source of truth.
    retention:
        Per-EVENT-series retention bound. Defaults to :data:`ENGINE_FIELD_RETENTION`.

    Returns
    -------
    tuple[FieldStore, Path]
        The store and its run-unique EVENT-field on-disk root (the caller removes
        this root on engine stop so sequential sessions never accrete orphaned
        gamestate parquets). Durable external-field parquets live on the shared
        canonical fields root and are deliberately NOT covered by that cleanup.
    """

    # Register EXACTLY the declared effective external field set
    # (the strategy's ``required_fields``), so a strategy calling
    # ``ctx.get_field(instrument, "xbrl_roe", ...)`` resolves in backtest/paper/live
    # iff it declared that field.
    # Registration only makes the name KNOWN; the series is loaded lazily on read
    # and raises FieldCoverageError if its parquet is absent. ``None``/empty ⇒ no
    # external fields (bars-only). This REPLACES Phase A's unconditional
    # "register every external definition" loop: the declared set is the source of
    # truth, and nothing reads an undeclared external field in a real run. A
    # genuine cross-source cadence/alignment conflict still raises inside
    # ``external_field_definitions()`` rather than silently overwriting. Names are
    # disjoint from the built-in BAR and gamestate EVENT fields.
    definitions = {d.name: d for d in builtin_bar_field_definitions()}
    declared_external: List[FieldDefinition] = []
    for definition in effective_fields.values():
        definitions[definition.name] = definition
        declared_external.append(definition)
    event_definitions = gamestate_field_definitions() + sports_gamestate_field_definitions()
    for definition in event_definitions:
        definitions[definition.name] = definition

    # Reads are uncached and ingestion replaces whole files, so a parquet
    # replaced on this engine's filesystem is read on the next call; the former
    # ``engine_static_field_refresh_unsupported`` ERROR ("stale until restart")
    # was wrong and hid EVENT ingested fields. The real risks are delivery of the
    # file and silent age; both are checked before launch by
    # ``rivus.application.compute.workers.engine.field_gate``. Here: one INFO naming every declared
    # external field (EVENT included) with the policy it is gated under.
    if declared_external:
        logger.info(
            "engine_declared_fields_resolved",
            extra={
                "fields": [
                    {
                        "name": d.name,
                        "cadence": d.cadence.value,
                        "delivery": (
                            "inline_live" if d.name in inline_live_field_names else "cold_store"
                        ),
                        "live_capable": policy.live_capable,
                        "max_age_days": policy.max_age_days,
                    }
                    for d, policy in (
                        (d, freshness_policy_for(d))
                        for d in sorted(declared_external, key=lambda d: d.name)
                    )
                ]
            },
        )

    # Run-unique root for the gamestate EVENT fields ONLY, keyed by the EXPLICIT
    # ``event_field_names`` allowlist below — never by cadence. Durable external
    # fields (including cadence=EVENT ones like funding_rate) are left on the
    # canonical fields root (``root=None`` below defaults to it inside
    # ``FieldStore.__init__``) so the engine child reads the parquets the trusted
    # parent prewarmed/ingested; if these were rooted here the run-unique
    # directory would be empty and every declared external field would raise
    # ``FieldCoverageError``. This uuid4 directory is what the engine-stop cleanup
    # removes, and it only ever holds appended EVENT-field parquets.
    event_root = (
        get_rivus_database_dir()
        / RIVUS_DATABASE_DIRNAME
        / FIELDS_DIRNAME
        / _ENGINE_STORE_SUBDIR
        / f"engine_{uuid.uuid4().hex}"
    )
    store = FieldStore(
        definitions,
        location=FieldStoreLocation(
            root=None,
            event_root=event_root,
            event_field_names=(
                frozenset(d.name for d in event_definitions) | inline_live_field_names
            ),
        ),
        policy=FieldSeriesPolicy(
            live_bars=historical_bars,
            retention=retention,
            carry_route=CarryRoute.ENGINE,
            observation_buffer=observation_buffer,
        ),
    )
    return store, event_root
