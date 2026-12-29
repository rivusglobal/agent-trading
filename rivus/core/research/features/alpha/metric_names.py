"""The alpha metric rename registry: legacy and canonical spellings of persisted metric names."""

from __future__ import annotations

from collections.abc import Mapping
from decimal import Decimal
from typing import Final, TypeAlias

#: Canonical spellings of every renamed persisted attribute (each is a real attribute written
#: or read by the evaluation path). The legacy spelling is the canonical one with ``peak_``
#: put before its ``ic`` / ``ir`` token; the registry is built from that rule so a legacy
#: name is never written out as a literal outside stored data.
_RENAMED_CANONICAL: Final[tuple[str, ...]] = (
    # gate vocabulary: these can appear in a worldview's accepted.rules
    "ic",
    "is_ic",
    "oos_ic",
    # evidence carried alongside the gate metrics
    "ic_horizon",
    "ic_n_observations",
    "oos_ic_n_observations",
    # sign-selection diagnostics (never gate rules)
    "raw_ic",
    "raw_ic_horizon",
    "raw_ir",
    "flipped_ic",
    "flipped_ic_horizon",
    "flipped_ir",
    "oos_raw_ic",
    "oos_raw_ic_horizon",
    "oos_raw_ir",
    "oos_flipped_ic",
    "oos_flipped_ic_horizon",
    "oos_flipped_ir",
    # externally-supplied-target variants
    "target_ic",
    "target_ir",
)


def _legacy_spelling(canonical: str) -> str:
    return "_".join(f"peak_{t}" if t in ("ic", "ir") else t for t in canonical.split("_"))


#: Every persisted attribute whose name changes, legacy -> canonical.
LEGACY_TO_CANONICAL: Final[dict[str, str]] = {
    _legacy_spelling(canonical): canonical for canonical in _RENAMED_CANONICAL
}

CANONICAL_TO_LEGACY: Final[dict[str, str]] = {
    canonical: legacy for legacy, canonical in LEGACY_TO_CANONICAL.items()
}

#: IR metrics that keep their ``peak_`` spelling. ``peak_ir`` was removed as a
#: gate rule and retained as a diagnostic; renaming it would reopen
#: that decision, and its IS/OOS counterparts must track it because
#: ``OOS_CLASSIFICATION_FIELDS`` substitutes one for the other.
UNRENAMED_IR_METRICS: Final[frozenset[str]] = frozenset({"peak_ir", "is_peak_ir", "oos_peak_ir"})

#: Every metric name this contract knows about, in either spelling. A criteria
#: rule naming something outside this set is a typo or an unproduced metric --
#: both of which classify silently as ``evaluating`` rather than failing. This
#: set is the RENAME registry (``LEGACY_TO_CANONICAL``), not a metric allowlist:
#: it holds neither ``residual_ic`` nor ``sharpe``, so it cannot be used to
#: decide whether a written field is a metric. The write boundary judges an
#: undeclared field by its VALUE type instead -- see
#: ``rivus.application.research.signals.dao._require_metrics_provenance``.
DECLARED_METRIC_NAMES: Final[frozenset[str]] = frozenset(
    set(LEGACY_TO_CANONICAL) | set(CANONICAL_TO_LEGACY) | UNRENAMED_IR_METRICS
)

#: The field ``gsi_pool_status_ic`` orders on. A row without it
#: is absent from ``query_accepted``, so it must be one ``SignalDAO`` always
#: writes -- asserted by a test, because the failure is a short read rather than
#: an error. (The legacy ``peak_ic``-keyed ``gsi_pool_status`` is no longer
#: read or written by code.)
GSI_PROJECTION_KEY_CANONICAL: Final[str] = "ic"
GSI_NAME_CANONICAL: Final[str] = "gsi_pool_status_ic"


def canonical_metric_name(name: str) -> str:
    """Return the canonical spelling of ``name``."""
    return LEGACY_TO_CANONICAL.get(name, name)


def metric_name_aliases(name: str) -> tuple[str, ...]:
    """Return every spelling of ``name``, canonical first."""
    canonical = canonical_metric_name(name)
    legacy = CANONICAL_TO_LEGACY.get(canonical)
    if legacy is None or legacy == canonical:
        return (canonical,)
    return (canonical, legacy)


#: What a stored metric holds: a number or a text label
#: (``ic_horizon`` is a wall-clock label on rows written before it became a bar count).
MetricValue: TypeAlias = int | float | Decimal | str


def metric_value_any_spelling(entry: Mapping[str, object], field: str) -> MetricValue | None:
    """``field``'s value from ``entry`` or its nested ``metrics`` map, under any declared spelling.

    A criteria rule names one spelling (``ic``); a stored row may carry another
    (``peak_ic``). ``None`` when no spelling holds a value. A value that is neither a number
    nor text is not a metric and raises.
    """
    metrics = entry.get("metrics")
    for name in metric_name_aliases(field):
        if isinstance(metrics, Mapping) and metrics.get(name) is not None:
            return _require_metric_value(field, metrics[name])
        if entry.get(name) is not None:
            return _require_metric_value(field, entry[name])
    return None


def _require_metric_value(field: str, value: object) -> MetricValue:
    if not isinstance(value, int | float | Decimal | str):
        raise TypeError(f"metric {field!r} holds {type(value).__name__}, not a number or text")
    return value


def metric_float(entry: Mapping[str, object], field: str) -> float | None:
    """``field`` as a float (a ``Decimal`` or numeric text is converted); ``None`` when absent."""
    value = metric_value_any_spelling(entry, field)
    return None if value is None else float(value)


def metric_int(entry: Mapping[str, object], field: str) -> int | None:
    """``field`` as an int (a ``Decimal`` count is converted); ``None`` when absent."""
    value = metric_value_any_spelling(entry, field)
    return None if value is None else int(value)


def widen_field_tuple(*fields: str) -> tuple[str, ...]:
    """Expand ``fields`` to every declared spelling, order-stable, deduped.

    Hand-written field tuples fail QUIETLY on unknown names (dropped field, evidence
    judged absent), so this is the one implementation.
    """
    return tuple(dict.fromkeys(alias for field in fields for alias in metric_name_aliases(field)))


def alias_widened_metrics(metrics: Mapping[str, object]) -> dict[str, object]:
    """A copy of ``metrics`` readable under EVERY declared spelling, without overwriting.

    Otherwise a lookup misses a present metric and the row classifies as ``evaluating``
    forever. Applied to IS-only rows too.
    """
    out = dict(metrics)
    for name in list(out):
        value = out[name]
        if value is None:
            continue
        for alias in metric_name_aliases(name):
            if out.get(alias) is None:
                out[alias] = value
    return out
