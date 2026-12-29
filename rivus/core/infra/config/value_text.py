"""What a config validation error may say about a user-supplied value.

A config comes from a user, so any string in it can be a credential pasted into the wrong field,
and a random 20-character secret has no shape a pattern can recognise. The error text therefore
follows a policy, not a filter: a value is echoed only when it is already known to be harmless.

* closed-set field (mode, exchange, log_level, ...): echoed only if it IS a member of the allowed
  set (the message lists the allowed values anyway); anything else is ``<str of 9-16 chars>``.
* bar frequency: also echoed when refused, if it has a frequency's shape (``4h``, ``1w``).
* free-form field: never echoed, only its type and a coarse length bucket. An ISO date or
  timestamp that parses is the one exception.
* instrument ids: echoed only as a bare ticker, or ``<known exchange prefix>:<pair>`` where the
  pair is a UUID/0x-hex64 condition id or a restricted-charset symbol with no credential shape and
  no word of 16+ characters; the rest are counted, not shown.
* unknown config keys: listed only if the code already knows the name (launch-envelope and
  provenance keys); every other key is counted, with a ``did you mean`` of a KNOWN field.
* a sub-parser exception is never echoed (its text quotes the submitted value).
Residual echoes: ``<known prefix>:<words under 16 chars>``, all-caps tickers up to 12 characters,
and a UUID/hex after a known prefix.
"""

from __future__ import annotations

import difflib
import re
from collections.abc import Collection, Iterable
from datetime import date, datetime
from enum import Enum

from rivus.core.infra.config.constant import (
    BAR_FREQUENCY_SHAPE,
    BARE_TICKER,
    CREDENTIAL_SHAPES,
    HEX64_ID,
    ISO_TIMESTAMP,
    LENGTH_BUCKET_BOUNDS,
    MAX_KEY_MATCH_CHARS,
    MAX_LISTED_ENTRIES,
    MAX_PAIR_WORD_CHARS,
    MAX_SAFE_ID_CHARS,
    PAIR_PART,
    UNKNOWN_KEY_MATCH_CUTOFF,
    UUID_ID,
)
from rivus.core.market_data.bar_stream.trade_print_screen import safe_log_text
from rivus.core.market_data.errors.code import stored_class_name


def _length_bucket(length: int) -> str:
    lower = 0
    for bound in LENGTH_BUCKET_BOUNDS:
        if length <= bound:
            return f"{lower}-{bound}"
        lower = bound + 1
    return f">{LENGTH_BUCKET_BOUNDS[-1]}"


def redact(raw: object) -> str:
    """The type of ``raw`` and, for a string, a coarse length bucket; never its content."""
    if type(raw) is str:
        return f"<str of {_length_bucket(len(raw))} chars>"
    return f"<{type(raw).__name__}>"


def timestamp_text(raw: object) -> str:
    """An ISO date/datetime that parses is echoed (digits only), anything else is redacted."""
    if type(raw) is str and ISO_TIMESTAMP.fullmatch(raw):
        try:
            date.fromisoformat(raw) if len(raw) == 10 else datetime.fromisoformat(raw)
        except ValueError:
            return redact(raw)
        return safe_log_text(raw)
    return redact(raw)


def closed_set_text(raw: object, allowed: Collection[str]) -> str:
    """``raw`` escaped and quoted when it is a member of ``allowed``, else :func:`redact`."""
    value = raw.value if isinstance(raw, Enum) else raw
    if type(value) is str and value in allowed:
        return safe_log_text(value)
    return redact(raw)


def bar_frequency_text(raw: object, allowed: Collection[str]) -> str:
    """A frequency-shaped ``raw`` is named even when refused; else :func:`closed_set_text`."""
    shaped = BAR_FREQUENCY_SHAPE.fullmatch(str(raw))
    return safe_log_text(shaped.group()) if shaped else closed_set_text(raw, allowed)


def closed_list_text(raw: object, allowed: Collection[str]) -> str:
    """A list/tuple rendered entry by entry under :func:`closed_set_text`, capped."""
    if not isinstance(raw, (list, tuple)):
        return redact(raw)
    shown = ", ".join(closed_set_text(entry, allowed) for entry in raw[:MAX_LISTED_ENTRIES])
    more = f" +{len(raw) - MAX_LISTED_ENTRIES} more" if len(raw) > MAX_LISTED_ENTRIES else ""
    return f"[{shown}{more}]"


def _has_credential_shape(text: str) -> bool:
    return any(shape.search(text) for shape in CREDENTIAL_SHAPES)


def is_safe_id(raw: object, known_prefixes: Collection[str]) -> bool:
    """A short upper-case ticker, or ``<known exchange prefix>:<pair>``.

    A bare UUID or 0x-hex64 is NOT safe: that is also the shape of a raw hex key, so it is
    echoed only after a known prefix (``<venue>:0x...``), where a condition id is expected. Any
    other pair must stay in the restricted charset, carry no credential shape and have no
    ``-``/``_``/``.``/``:``/``/``-separated word of ``MAX_PAIR_WORD_CHARS`` or more (a long unbroken
    run after a legitimate prefix is a pasted secret, not a symbol).
    ``PAIR_PART`` bounds the pair to 120 characters before the credential-shape regexes run, so
    they only ever see bounded input.
    """
    if type(raw) is not str:
        return False
    if BARE_TICKER.fullmatch(raw):
        return True
    prefix, separator, pair = raw.partition(":")
    if separator != ":" or prefix not in known_prefixes:
        return False
    if UUID_ID.fullmatch(pair) or HEX64_ID.fullmatch(pair):
        return True
    return (
        PAIR_PART.fullmatch(pair) is not None
        and not _has_credential_shape(pair)
        and all(len(word) < MAX_PAIR_WORD_CHARS for word in re.split(r"[-_.:/]", pair))
    )


def id_text(raw: object, known_prefixes: Collection[str]) -> str:
    """One instrument id echoed when it is a safe id, else :func:`redact`."""
    return safe_log_text(raw, MAX_SAFE_ID_CHARS) if is_safe_id(raw, known_prefixes) else redact(raw)


def ids_text(raw: object, known_prefixes: Collection[str]) -> str:
    """A list of instrument ids: the safe ones listed, the rest counted as not shown."""
    if not isinstance(raw, (list, tuple, set, frozenset)):
        return redact(raw)
    entries = sorted(raw, key=str) if isinstance(raw, (set, frozenset)) else list(raw)
    safe = [entry for entry in entries if is_safe_id(entry, known_prefixes)]
    shown = safe[:MAX_LISTED_ENTRIES]
    hidden = len(entries) - len(shown)
    listed = "[" + ", ".join(safe_log_text(entry, MAX_SAFE_ID_CHARS) for entry in shown) + "]"
    if not hidden:
        return listed
    return (
        f"{listed} and <{hidden} entries not shown>" if shown else f"<{hidden} entries not shown>"
    )


def unknown_keys_text(
    keys: Iterable[object], known: Collection[str], recognised: Collection[str]
) -> str:
    """The rejected keys: names the code itself already knows are listed, the rest are counted.

    A key is user text (a secret pasted as a key is possible), so it is never echoed unless it is
    one of ``recognised`` (a static set such as the launch-envelope keys, whose message tells the
    caller to strip them). Any other key only contributes ``did you mean`` of the KNOWN field name
    it nearly matches; only the first ``MAX_LISTED_ENTRIES`` are fuzzy-matched (each over its first
    ``MAX_KEY_MATCH_CHARS`` characters), so the CPU and the text stay bounded however many keys a
    request carries, while the count covers them all.
    """
    keys = list(keys)
    listed = sorted(key for key in keys if type(key) is str and key in recognised)
    others = [key for key in keys if not (type(key) is str and key in recognised)]
    hints = []
    for key in others[:MAX_LISTED_ENTRIES]:
        if type(key) is not str:
            continue
        match = difflib.get_close_matches(
            key[:MAX_KEY_MATCH_CHARS], known, n=1, cutoff=UNKNOWN_KEY_MATCH_CUTOFF
        )
        if match:
            hints.append(safe_log_text(match[0]))
    parts = [safe_log_text(key)[1:-1] for key in listed]
    if others:
        parts.append(f"{len(others)} unrecognised key(s)")
    did_you_mean = f"; did you mean {', '.join(sorted(set(hints)))}" if hints else ""
    return ", ".join(parts) + did_you_mean


def withheld_text(exc: BaseException) -> str:
    """A sub-parser failure: its type only, because its message quotes the submitted value."""
    return f"{stored_class_name(exc)}, detail withheld (it may quote submitted values)"
