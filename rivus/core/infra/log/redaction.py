"""Log fields that carry a raw internal user id and must never be rendered.

Also holds the registered secret VALUES that ``PromoteContextAttrsFilter`` masks.
This is accident prevention for LOGGING only, not a security boundary: the filter is attached per
handler, so a handler without it, ``print()`` / direct ``sys.stdout`` / ``sys.stderr`` writes,
uncaught-traceback output and a child's raw stderr (captured into the job log) are NOT masked.
A process also masks only values registered in that process; a spawned child registers the ones
it inherits via ``register_injected_env_secrets_for_log_masking``. Values are masked in the
spellings of ``secret_forms``, not any other transform:
an encoded or transformed copy (base64, html-escaped, mixed-case percent hex, a multiline value
logged one line per record unless the loader registered the lines) is not matched, and
neither is a PARTIAL value (a ``%.12s`` prefix) or a key containing a quote or backslash once
``%r`` / JSON escapes it. ``extra`` values go through ``mask_extra_value``: a value is passed on
as the original object only when fully scanned; an object of an unread type (anything but JSON
types, bytes, exceptions and cheap leaves such as dates/Decimal/UUID/Path/Enum) is replaced by
its ``<TypeName>`` rendering whenever a secret is registered. The process-wide set only grows: after
a key rotation the old value stays masked and the
new one is masked from its first fetch. A user credential in a ``secret_scope()`` is the
opposite: a rotation replaces the previous value, and the scope's values go when it ends.

Limits of the masker (known, accepted; do not read the mask as a guarantee):
* A secret shorter than ``MIN_REGISTERED_SECRET_CHARS`` is never registered, so never masked.
* Matching is exact and case-sensitive; overlapping secrets can leave a visible tail.
* The process-wide registry holds operator and platform secrets. A tenant's credentials go to a
  ``secret_scope()``: masked in records of that thread/task and contexts copied from it, dropped
  when it ends. A record from a thread without the context is masked with every live scope's
  values.
* Under ``secret_scope()`` a bare thread outliving the scope stops masking, a rotated token's old
  value is not masked, and an exception escaping the ``with`` is logged unmasked.
* Never start shared long-lived tasks or schedule onto a shared loop inside ``secret_scope()``:
  they capture the first tenant's scope and leak later tenants' values.
* ``secret_scope()`` values are matched literally; process-wide ones also JSON-escaped,
  ``repr``/``unicode_escape`` and percent-encoded (``secret_forms``). Pass the raw value to
  ``safe_log_text``, which masks before escaping.
* Never ``safe_log_text(str(exc))`` an exception that embeds ``repr()`` of a wire value (the
  escaped secret no longer matches): log the exception type and field name.
"""

from __future__ import annotations

import bisect
import contextlib
import contextvars
import datetime
import decimal
import enum
import itertools
import json
import logging
import pathlib
import re
import threading
import urllib.parse
import uuid
from collections.abc import Iterable, Iterator
from typing import TypeVar, overload

from rivus.core.infra.failures.closed import attempt
from rivus.core.infra.process.state import ProcessCache, register_process_cache

logger = logging.getLogger(__name__)

REDACTED_LOG_KEYS = frozenset(
    {"user_id", "owner_user_id", "target_user_id", "caller_user_id", "session_user_id"}
)

UNKNOWN_USERNAME = "unknown-user"


def scrub_user_id(text: str, user_id: str | None, username: str | None) -> str:
    r"""Replace the whole-token ``user_id`` (raw or ``@``-encoded) in ``text`` by the handle.

    Only the bound user's id is knowable, so sites naming ANOTHER owner must not
    interpolate it at all. A token is a run of ``[\\w@%+-]``.
    """
    if not user_id:
        return text
    handle = username or UNKNOWN_USERNAME
    # A function replacement, never a template: a username is any 1-64 characters, and
    # ``\`` or ``\g<0>`` in a template would raise or echo the matched raw id.
    return _user_id_pattern(user_id).sub(lambda _match: handle, text)


_V = TypeVar("_V")


@overload
def scrub_user_id_json(value: str, user_id: str | None, username: str | None) -> str: ...


@overload
def scrub_user_id_json(
    value: dict[str, _V], user_id: str | None, username: str | None
) -> dict[str, object]: ...


@overload
def scrub_user_id_json(value: object, user_id: str | None, username: str | None) -> object: ...


def scrub_user_id_json(value: object, user_id: str | None, username: str | None) -> object:
    """``scrub_user_id`` over every string leaf of a JSON-shaped value (dict values, list items)."""
    if isinstance(value, str):
        return scrub_user_id(value, user_id, username)
    if isinstance(value, dict):
        return {key: scrub_user_id_json(item, user_id, username) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [scrub_user_id_json(item, user_id, username) for item in value]
    return value


MAX_USER_ID_PATTERNS = 1024
_USER_ID_PATTERNS: ProcessCache[str, re.Pattern[str]] = ProcessCache(
    "rivus.core.infra.log.redaction._USER_ID_PATTERNS"
)


def _user_id_pattern(user_id: str) -> re.Pattern[str]:
    """The whole-token pattern for ``user_id``, compiled once per id (logging runs it per
    record). The table is emptied when it reaches ``MAX_USER_ID_PATTERNS`` ids."""
    cached = _USER_ID_PATTERNS.get(user_id)
    if cached is not None:
        return cached
    forms = {user_id, user_id.replace("@", "%40")}
    pattern = "|".join(re.escape(form) for form in sorted(forms, key=len, reverse=True))
    compiled = re.compile(rf"(?<![\w@%+-])(?:{pattern})(?![\w@%+-])")
    if len(_USER_ID_PATTERNS) >= MAX_USER_ID_PATTERNS:
        _USER_ID_PATTERNS.clear()
    _USER_ID_PATTERNS[user_id] = compiled
    return compiled


# Exact secret VALUES known to this process: vendor keys fetched through the job-token
# route. Values shorter than this are not registered (they would mask ordinary words); every
# vendor key and secret the route serves is far longer.
MIN_REGISTERED_SECRET_CHARS = 8
SECRET_MASK = "[REDACTED]"

_LOWER_HEX = re.compile(r"%[0-9A-F]{2}")


def secret_forms(value: str) -> tuple[str, ...]:
    """The spellings of ``value`` a log line can carry, each a candidate for masking.

    Applying the minimum-length floor is the caller's job.
    """
    stripped = value.strip()
    forms = [value, stripped]
    for base in dict.fromkeys(forms):
        forms.append(json.dumps(base)[1:-1])
        forms.append(base.encode("unicode_escape").decode("ascii"))
        forms.append(repr(base)[1:-1])
        for quoted in (
            urllib.parse.quote(base, safe=""),
            urllib.parse.quote(base),
            urllib.parse.quote_plus(base),
        ):
            forms.append(quoted)
            forms.append(_LOWER_HEX.sub(lambda m: m.group().lower(), quoted))
    return tuple(dict.fromkeys(forms))


class SecretRegistry:
    """The process's secret state: the registered values, the live scopes and the cached union of
    the live scopes' values.

    The module holds one instance. Secret values live only in its tuples, never in a
    ``ProcessCache`` key or a log record."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        # Longest first, so a value that contains another is masked whole. Replaced as one tuple
        # under the lock; readers take a single reference and never see a partial update.
        self.values: tuple[str, ...] = ()
        self._seen: set[str] = set()
        self._live_scopes_lock = threading.Lock()
        self._live_scopes: tuple[SecretScope, ...] = ()
        self._generation_lock = threading.Lock()
        self._unbound_generation = 0
        self._unbound_state: tuple[int, tuple[str, ...]] = (0, ())

    def register(self, supplied: list[str]) -> None:
        """Insert the new forms of ``supplied`` into the longest-first order one by one (no
        re-sort of the registry)."""
        with self._lock:
            fresh = {
                v
                for value in supplied
                for v in secret_forms(value)
                if len(v) >= MIN_REGISTERED_SECRET_CHARS and v not in self._seen
            }
            if not fresh:
                return
            ordered = list(self.values)
            lengths = [-len(v) for v in ordered]
            for v in fresh:
                index = bisect.bisect_right(lengths, -len(v))
                ordered.insert(index, v)
                lengths.insert(index, -len(v))
            self._seen.update(fresh)
            self.values = tuple(ordered)

    def clear(self) -> None:
        with self._lock:
            self.values = ()
            self._seen.clear()

    def mark_unbound_snapshot_stale(self) -> None:
        with self._generation_lock:
            self._unbound_generation += 1

    def unbound_values(self) -> tuple[str, ...]:
        state = self._unbound_state
        if state[0] == self._unbound_generation:
            return state[1]
        with self._live_scopes_lock:
            while self._unbound_state[0] != self._unbound_generation:
                generation = self._unbound_generation
                snapshot = tuple(
                    sorted(
                        {v for live in self._live_scopes for v in live.values},
                        key=len,
                        reverse=True,
                    )
                )
                self._unbound_state = (generation, snapshot)
            return self._unbound_state[1]

    def enter_scope(self, scope: SecretScope) -> None:
        with self._live_scopes_lock:
            self._live_scopes = self._live_scopes + (scope,)

    def leave_scope(self, scope: SecretScope) -> None:
        with self._live_scopes_lock:
            self._live_scopes = tuple(live for live in self._live_scopes if live is not scope)
        self.mark_unbound_snapshot_stale()


_SECRETS = SecretRegistry()


def register_secret_values(values: Iterable[str]) -> None:
    """Add exact secret values to the set every log handler masks.

    Called where a secret enters the process, never with a name or path. Registered as
    given, stripped and escaped (``secret_forms``). Values under
    ``MIN_REGISTERED_SECRET_CHARS`` are ignored with a warning (length only). The set
    only grows: a rotated key's old value stays masked.
    """
    supplied = list(values)
    for value in supplied:
        if 0 < len(value.strip()) < MIN_REGISTERED_SECRET_CHARS:
            logger.warning(
                "secret_value_below_mask_floor",
                extra={"length": len(value.strip()), "floor": MIN_REGISTERED_SECRET_CHARS},
            )
    _SECRETS.register(supplied)


class ClosedSecretScopeError(RuntimeError):
    """A value was registered on a ``SecretScope`` that has ended and no longer masks anything."""


class SecretScope:
    """Secret values of ONE tenant job, masked only while the scope is active and dropped at
    its end.

    Held per slot (``<owner>/<field>``); replacing a slot evicts its older values, so a
    rotating token never accumulates. ``values`` (longest first) is swapped as one tuple
    so other threads never see a partial update.
    """

    def __init__(self, parent: SecretScope | None) -> None:
        self._parent = parent
        self._lock = threading.Lock()
        self._slots: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {}
        self.values: tuple[str, ...] = ()
        self.closed = False

    @staticmethod
    def _forms(values: Iterable[str]) -> tuple[str, ...]:
        """``values`` as given and stripped, floor ``MIN_REGISTERED_SECRET_CHARS``, no repeats."""
        return tuple(
            dict.fromkeys(
                v
                for value in values
                for v in (value, value.strip())
                if len(v) >= MIN_REGISTERED_SECRET_CHARS
            )
        )

    def _publish(self) -> None:
        """Rebuild ``values`` from the slots. Caller holds ``_lock``."""
        every = {v for primaries, lines in self._slots.values() for v in (*primaries, *lines)}
        self.values = tuple(sorted(every, key=len, reverse=True))

    def _require_open(self) -> None:
        """Refuse a registration on an ended scope (caller holds ``_lock``, which ``clear``
        takes)."""
        if self.closed:
            raise ClosedSecretScopeError(
                "secret scope is closed: it no longer masks, so it cannot hold a value"
            )

    def replace(self, slot: str, values: Iterable[str]) -> None:
        """Make ``values`` the slot's primaries (and drop its older values).

        Raises ``ClosedSecretScopeError`` once the scope has ended: a value stored then would
        never be masked."""
        primaries = self._forms(values)
        with self._lock:
            self._require_open()
            self._slots[slot] = (primaries, ())
            self._publish()
        _SECRETS.mark_unbound_snapshot_stale()

    def replace_with_lines(
        self, slot: str, primary: str, lines: Iterable[str], max_lines: int
    ) -> int:
        """Make ``primary`` the slot's primary and ``lines`` its secondary values, atomically.

        The primary is never refused. The scope holds at most ``max_lines`` secondary values
        across slots (the slot's own old ones not counted). Returns how many were dropped
        (the caller warns, naming none). Raises ``ClosedSecretScopeError`` after scope end.
        """
        wanted = self._forms(lines)
        with self._lock:
            self._require_open()
            others = sum(len(held) for name, (_, held) in self._slots.items() if name != slot)
            kept = wanted[: max(max_lines - others, 0)]
            self._slots[slot] = (self._forms([primary]), kept)
            self._publish()
        _SECRETS.mark_unbound_snapshot_stale()
        return len(wanted) - len(kept)

    def clear(self) -> None:
        with self._lock:
            self._slots.clear()
            self.values = ()
            self.closed = True
        _SECRETS.mark_unbound_snapshot_stale()

    def groups(self) -> tuple[tuple[str, ...], ...] | None:
        """This scope's value tuple, then every enclosing scope's
        (an inner scope never hides them).
        """
        scope: SecretScope | None = self
        groups: list[tuple[str, ...]] = []
        while scope is not None:
            if scope.closed:
                return None
            groups.append(scope.values)
            scope = scope._parent
        return tuple(groups)


# Scopes not yet exited. A record emitted where no scope is bound (a bare ``threading.Thread`` or
# a ``run_in_executor`` worker started inside a scope does not inherit the context, and neither
# does a task or context whose scope has ended) is masked with ALL of them: fail closed,
# over-masking another tenant's concurrent value rather than leaking this one. Its cost is the
# live scopes x their per-scope budget (a worker runs tens of jobs, not thousands); a scope-bound
# context pays only for its own chain. The union is a cached ``(generation, snapshot)`` pair,
# rebuilt lazily under the lock once the generation moved. A reader never returns a snapshot older
# than the generation it saw: while stale it waits for the rebuild (which re-checks the generation
# after building), so a value registered before the read is always in what it masks with.

_active_scope: contextvars.ContextVar[SecretScope | None] = contextvars.ContextVar(
    "rivus_secret_scope", default=None
)


def active_secret_scope() -> SecretScope | None:
    return _active_scope.get()


@contextlib.contextmanager
def secret_scope() -> Iterator[SecretScope]:
    """Scope user-credential values registered inside to records emitted inside.

    This thread/task and contexts copied from it mask only this scope's values; a thread
    or executor started inside does not inherit it and masks with every live scope's
    values. Values are cleared on exit.
    """
    scope = SecretScope(_active_scope.get())
    token = _active_scope.set(scope)
    _SECRETS.enter_scope(scope)
    try:
        yield scope
    finally:
        _active_scope.reset(token)
        scope.clear()
        _SECRETS.leave_scope(scope)


def _value_groups() -> tuple[tuple[str, ...], ...]:
    """Longest-first value tuples to mask with: process-wide, then the bound scope chain's (every
    live scope's cached union when none is bound or the bound scope has ended). No per-call
    concatenation of the values.
    """
    scope = _active_scope.get()
    groups = None if scope is None else scope.groups()
    if groups is None:
        return (_SECRETS.values, _SECRETS.unbound_values())
    return (_SECRETS.values, *groups)


def mask_secret_values(text: str) -> str:
    """``text`` with every registered secret value (process-wide and active scope) replaced."""
    for group in _value_groups():
        for value in group:
            text = text.replace(value, SECRET_MASK)
    return text


MAX_RENDERED_EXTRA_CHARS = 65_536
UNRENDERABLE_EXTRA = "<unrenderable>"
TRUNCATED_EXTRA_MARKER = "...<truncated>"
# Leaves whose str() is cheap and bounded: read (stringified and masked) like the formatter would.
_READABLE_LEAF_TYPES = (
    datetime.date,
    datetime.time,
    datetime.timedelta,
    decimal.Decimal,
    uuid.UUID,
    pathlib.PurePath,
    enum.Enum,
)


def mask_extra_value(value: object) -> object:
    """``value`` itself only when provably free of registered secrets, else masked text.

    The original is returned only when its whole JSON rendering fit
    ``MAX_RENDERED_EXTRA_CHARS``, held only JSON/bytes/exception/cheap leaf types and had
    no secret. Otherwise the masked rendering (unknown types as ``<TypeName>``, cut after
    masking so a secret straddling the cut is caught, ending
    ``TRUNCATED_EXTRA_MARKER``; unrenderable is ``UNRENDERABLE_EXTRA``). Never raises.
    """
    if isinstance(value, str):
        return mask_secret_values(value)
    if value is None or isinstance(value, (bool, int, float)):
        return value
    limit = MAX_RENDERED_EXTRA_CHARS + max((len(g[0]) for g in _value_groups() if g), default=0)
    unread = False
    cut = False

    def leaf_text(obj: object) -> object:
        # bounded reads: never copy or expand more than ``limit`` + 1 items of a huge leaf
        nonlocal unread, cut
        if isinstance(obj, (bytes, bytearray)):
            cut = cut or len(obj) > limit
            return bytes(obj[: limit + 1]).decode("utf-8", errors="replace")
        if isinstance(obj, BaseException):
            return f"{type(obj).__name__}: {obj}"
        if isinstance(obj, (set, frozenset)):
            cut = cut or len(obj) > limit
            return list(itertools.islice(obj, limit + 1))
        if isinstance(obj, _READABLE_LEAF_TYPES):
            return str(obj)
        unread = True
        return f"<{type(obj).__name__}>"

    chunks: list[str] = []

    def render() -> bool:
        nonlocal cut
        size = 0
        # no skipkeys: a key that is not str/int/float/bool/None raises, like the real formatters
        for chunk in json.JSONEncoder(default=leaf_text).iterencode(value):
            if size + len(chunk) > limit:
                chunks.append(chunk[: limit - size + 1])
                cut = True
                break
            chunks.append(chunk)
            size += len(chunk)
        return True

    # a log filter must never raise into the caller's log call; leaf ``__str__`` is user code
    rendering = attempt("log_redaction.render_extra", render)
    if rendering.failure is not None or not rendering.value:
        return UNRENDERABLE_EXTRA
    rendered = "".join(chunks)
    masked = mask_secret_values(rendered)
    if len(masked) > MAX_RENDERED_EXTRA_CHARS or cut:
        return masked[:MAX_RENDERED_EXTRA_CHARS] + TRUNCATED_EXTRA_MARKER
    if unread or masked != rendered:
        return masked
    return value


def secret_values_registered() -> bool:
    return any(_value_groups())


def _clear_registered_secret_values() -> None:
    _SECRETS.clear()


register_process_cache("rivus.core.infra.log.redaction._SECRETS", _clear_registered_secret_values)
