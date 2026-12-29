"""Which fill rules a stored backtest result ran, and the sentences that say so.

A result without the mark ran rules 1. Stored results are never recomputed.
"""

from __future__ import annotations

from collections.abc import MutableMapping
from typing import Annotated, Literal

from pydantic import BaseModel, Field, RootModel, StrictInt, TypeAdapter

from rivus.core.infra.storage.json_value import JsonValue
from rivus.core.research.analysis.constant import FILL_RULES, FILL_RULES_SUMMARY_KEY

UNMARKED_FILL_RULES = 1


class _Marked(BaseModel):
    fill_rules: StrictInt


class _WithMark(BaseModel):
    has_mark: Literal[True] = True
    payload: _Marked


class _WithoutMark(BaseModel):
    has_mark: Literal[False] = False
    payload: object


class _Fields(RootModel[dict[str, object]]):
    pass


class _WithFields(BaseModel):
    has_fields: Literal[True] = True
    payload: _Fields


class _WithoutFields(BaseModel):
    has_fields: Literal[False] = False
    payload: object


# A stored result is read as the shape when it fits and passed through unchanged when not.
_MARKED: TypeAdapter[_WithMark | _WithoutMark] = TypeAdapter(
    Annotated[_WithMark | _WithoutMark, Field(union_mode="left_to_right")]
)
_FIELDS: TypeAdapter[_WithFields | _WithoutFields] = TypeAdapter(
    Annotated[_WithFields | _WithoutFields, Field(union_mode="left_to_right")]
)


def rules_of(result: object) -> int:
    parsed = _MARKED.validate_python({"payload": result})
    if parsed.has_mark:
        return parsed.payload.fill_rules
    return UNMARKED_FILL_RULES


def note(result: object) -> str:
    rules = rules_of(result)
    if rules == FILL_RULES:
        return f"Fill rules {rules}."
    return (
        f"Fill rules {rules}, older than the current rules {FILL_RULES}: running this backtest "
        "again can give different numbers."
    )


def stated_result(result: object) -> object:
    """A job result that always says which rules it ran."""
    parsed = _FIELDS.validate_python({"payload": result})
    if parsed.has_fields:
        return {
            **parsed.payload.root,
            FILL_RULES_SUMMARY_KEY: rules_of(result),
            "fill_rules_note": note(result),
        }
    return parsed.payload


def comparison_warning(first: object, second: object) -> str | None:
    """The sentence a comparison of two results with different rules must carry."""
    a, b = rules_of(first), rules_of(second)
    if a == b:
        return None
    return (
        f"These two results ran different fill rules ({a} and {b}): the difference between them "
        "is not only from the strategy or its settings."
    )


def refresh_phase_warning(metrics: MutableMapping[str, JsonValue]) -> None:
    """In-sample and out-of-sample figures stand side by side: warn while their rules differ."""
    warning = None
    if metrics.get("is_sharpe") is not None and metrics.get("oos_sharpe") is not None:
        warning = comparison_warning(
            {FILL_RULES_SUMMARY_KEY: metrics.get("is_fill_rules")},
            {FILL_RULES_SUMMARY_KEY: metrics.get("oos_fill_rules")},
        )
    if warning is None:
        metrics.pop("fill_rules_warning", None)
    else:
        metrics["fill_rules_warning"] = warning
