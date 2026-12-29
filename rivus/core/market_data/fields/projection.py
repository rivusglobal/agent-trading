"""Which top-level fields (and one level of nested fields) of a stored JSON row a reader needs.

A reader that uses a dozen fields of an 18 kB row should not ship, parse and
re-serialise the rest. The Postgres store applies a projection in SQL
(``PostgresBackend.query_prefix_fields``); every other path applies it here, so both
produce the same dict: a requested field is present exactly when the stored row has it
(an explicit ``null`` stays ``null``, which matters to ``{**earlier, **row}`` merges).
"""

from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class FieldProjection:
    """``fields`` are kept whole; each ``nested`` parent keeps only its listed children.

    Each ``elements`` field is a list whose object elements keep only the listed children
    (a ledger of 40 keys per row read for two of them).
    """

    fields: tuple[str, ...]
    nested: tuple[tuple[str, tuple[str, ...]], ...] = ()
    elements: tuple[tuple[str, tuple[str, ...]], ...] = ()
    # ``(array_field, keys)``: ``array_field`` is one of ``fields``; in each of its object elements
    # every key in ``keys`` is reduced to ``true`` when its value is truthy and dropped when it is
    # not, so a reader that only asks "is it set?" (a chat message's ``trace``) is not shipped the
    # value.
    element_flags: tuple[tuple[str, tuple[str, ...]], ...] = ()

    def __post_init__(self) -> None:
        names = [
            *self.fields,
            *(parent for parent, _children in self.nested),
            *(parent for parent, _children in self.elements),
        ]
        if len(set(names)) != len(names):
            raise ValueError("FieldProjection fields must be unique and each in one group only")
        flagged = [array_field for array_field, _keys in self.element_flags]
        if len(set(flagged)) != len(flagged) or not set(flagged) <= set(self.fields):
            raise ValueError("element_flags must name each of the whole fields at most once")

    @property
    def top_level_keys(self) -> list[str]:
        return [
            *self.fields,
            *(parent for parent, _children in self.nested),
            *(parent for parent, _children in self.elements),
        ]

    def apply(self, body: Mapping[str, object]) -> dict[str, object]:  # stored JSON row
        out = {field: body[field] for field in self.fields if field in body}
        for parent, children in self.nested:
            if parent not in body:
                continue
            value = body[parent]
            # A non-object value (string, list, null) has no children to keep.
            out[parent] = (
                {child: value[child] for child in children if child in value}
                if isinstance(value, Mapping)
                else value
            )
        for parent, children in self.elements:
            if parent not in body:
                continue
            value = body[parent]
            # A non-list value has no elements; a non-object element has no children.
            out[parent] = (
                [
                    {child: item[child] for child in children if child in item}
                    if isinstance(item, Mapping)
                    else item
                    for item in value
                ]
                if isinstance(value, list)
                else value
            )
        for array_field, keys in self.element_flags:
            elements = out.get(array_field)
            if isinstance(elements, list):
                out[array_field] = [_flag_keys(element, keys) for element in elements]
        return out


def _flag_keys(element: object, keys: tuple[str, ...]) -> object:
    """``element`` with each of ``keys`` reduced to ``True`` when truthy, dropped otherwise."""
    if not isinstance(element, Mapping):
        return element
    return {
        key: (True if key in keys else value)
        for key, value in element.items()
        if key not in keys or value
    }
