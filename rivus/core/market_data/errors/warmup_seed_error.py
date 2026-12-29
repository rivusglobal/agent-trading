"""WarmupSeedError: a paper/live warmup history fetch failed, with the facts to classify it.

The bare ``RuntimeError`` this replaces named only the instrument and frequency, so a
geo block (403/451), a rate limit (429) and a bad instrument id were
indistinguishable from the engine's terminal error (a crypto perp
paper warmup). The message carries the venue, the
client endpoint called, the request path and HTTP status when the cause has them,
the requested window, the declared warmup depth, and the cause's type.

Cause text is untrusted: venue clients embed raw response bodies in their
exceptions. The only body text that reaches the message is a typed venue fault's
(:class:`TransientVenueError`, :class:`VenueHTTPError`) JSON ``code`` and ``msg``
fields (the shape the crypto venues' error bodies share). Each is scrubbed (URL
userinfo with or without a scheme, query strings, ``apiKey=``/``token=``-style
parameters, credential-named env values in plain, URL-encoded, base64 and hex form),
collapsed to one line with control characters removed, and capped. HTML/WAF pages,
non-JSON text and every untyped cause contribute their type and HTTP status only;
the full cause stays on the chained ``__cause__`` for the operator log.

The redaction is best effort, not a proof: a credential that is in no env var (or
shorter than the minimum length) and appears in a venue's JSON ``msg`` outside the
recognised URL, parameter and header shapes is not recognisable as one; NFKC does
not fold cross-script homoglyphs (a Cyrillic "а" stays distinct from Latin "a"), so
an env secret retyped in look-alike letters is not matched either.
"""

from __future__ import annotations

import base64
import json
import re
import unicodedata
from dataclasses import dataclass
from datetime import datetime
from typing import Final
from urllib.parse import quote, unquote, urlsplit

from rivus.core.market_data.constant import (
    WARMUP_SEED_CAUSE_FIELD_MAX_CHARS,
    WARMUP_SEED_HARMLESS_ENV_VALUES,
    WARMUP_SEED_MIN_REDACTED_ENV_VALUE_LENGTH,
    WARMUP_SEED_RAW_FIELD_MAX_CHARS,
    WARMUP_SEED_TOKEN_SEGMENT_MIN_CHARS,
)
from rivus.core.market_data.errors.code import stored_class_name
from rivus.core.market_data.fetch.errors import TransientVenueError, VenueHTTPError
from rivus.core.market_data.hooks.warmup_cause_hook import require_warmup_cause_readers

_REDACTED: Final[str] = "<redacted>"
_TRUNCATED: Final[str] = "...<truncated>"
# Every redactor runs on a field already cut to WARMUP_SEED_RAW_FIELD_MAX_CHARS (480),
# so work is bounded per field. Quantifier bounds are >= that length on purpose: a
# bound SHORTER than the field would stop matching a long secret and expose it.
_QUERY_STRING_RE: Final[re.Pattern[str]] = re.compile(r"\?(?!<redacted>)[^\s'\"<>)]{0,480}")
# Greedy to the LAST ``@`` before the next ``/``: a password may contain ``@``.
_URL_USERINFO_RE: Final[re.Pattern[str]] = re.compile(r"//[^/\s]{0,480}@")
_BARE_USERINFO_RE: Final[re.Pattern[str]] = re.compile(
    r"(?<![\w/])[\w.%+\-]{1,480}:[^\s/]{0,480}@(?=[\w\-])"
)
# keyword=value, keyword: value, "keyword": "value" (query, header, JSON forms).
_CREDENTIAL_PARAM_RE: Final[re.Pattern[str]] = re.compile(
    r"(?i)\b(api[_-]?key|access[_-]?key|\w{0,480}token|client[_-]?secret|secret|signature|sig"
    r"|sign|passphrase|password|refresh|(?:ok-)?access-(?:sign|key|passphrase))\b"
    r"([\"']?\s{0,480}[=:]\s{0,480}[\"']?)(?!<redacted>)[^\s&'\",}]{1,480}"
)
# ``Bearer``/``Basic`` credentials, only when token-shaped (a digit or one of
# ``+/=._-``), so "basic checks failed" survives.
_AUTH_SCHEME_RE: Final[re.Pattern[str]] = re.compile(
    r"(?i)\b(bearer|basic)\s{1,480}(?!<redacted>)"
    r"(?=[A-Za-z]{0,480}[0-9+/=._~\-])[A-Za-z0-9._~+/\-]{6,480}={0,2}"
)
# The password of an env value that is itself a URL with userinfo (a proxy URL).
# Env values are operator-set, not venue input: unbounded so a long password matches.
_ENV_URL_PASSWORD_RE: Final[re.Pattern[str]] = re.compile(r"://[^/\s:@]*:([^/\s]+)@")
_CREDENTIAL_ENV_NAME_RE: Final[re.Pattern[str]] = re.compile(
    r"KEY|SECRET|TOKEN|PASS|CREDENTIAL|SIGNATURE|AUTH|PROXY|URL|DSN|ENDPOINT", re.IGNORECASE
)
_TOKEN_SEGMENT_RE: Final[re.Pattern[str]] = re.compile(
    rf"[A-Za-z0-9_\-.=~:]{{{WARMUP_SEED_TOKEN_SEGMENT_MIN_CHARS},}}"
)
_TEXT_BEARING_CAUSES: Final[tuple[type[BaseException], ...]] = (
    TransientVenueError,
    VenueHTTPError,
)


def _normalize(text: str) -> str:
    """The one canonical form every redactor sees: NFKC, no control/format chars, one line.

    Runs BEFORE redaction, never after: a normalization applied to already-redacted
    text could reassemble a secret the redactors never saw whole (split by a
    zero-width space, a newline, or written in fullwidth look-alikes).
    """
    text = unicodedata.normalize("NFKC", text)
    # Whitespace (incl. CR/LF, U+2028, U+0085) becomes a separator; every other
    # control (Cc) or format (Cf: zero-width, bidi) character is dropped.
    text = "".join(
        " " if ch.isspace() else ch
        for ch in text
        if ch.isspace() or unicodedata.category(ch) not in ("Cc", "Cf")
    )
    return " ".join(text.split())


def _env_secret_patterns() -> list[re.Pattern[str]]:
    """Every credential-named env value, in each encoded form, matched across spaces."""
    secrets: set[str] = set()
    for name, value in require_warmup_cause_readers().environment().items():
        if (
            len(value) >= WARMUP_SEED_MIN_REDACTED_ENV_VALUE_LENGTH
            and value.lower() not in WARMUP_SEED_HARMLESS_ENV_VALUES
            and _CREDENTIAL_ENV_NAME_RE.search(name)
        ):
            secrets.add(value)
            for password in _ENV_URL_PASSWORD_RE.findall(value):
                secrets.update((password, unquote(password)))
    forms: set[str] = set()
    for secret in secrets:
        if len(secret) < WARMUP_SEED_MIN_REDACTED_ENV_VALUE_LENGTH:
            continue
        raw = secret.encode()
        for form in (
            secret,
            quote(secret, safe=""),
            base64.b64encode(raw).decode(),
            base64.urlsafe_b64encode(raw).decode().rstrip("="),
            raw.hex(),
            raw.hex().upper(),
        ):
            forms.add(_normalize(form).replace(" ", ""))
    # Longest first, so a value's encoded form is not half-replaced by a shorter one.
    return [
        re.compile(" ?".join(re.escape(ch) for ch in form))
        for form in sorted(forms, key=len, reverse=True)
        if form
    ]


def _redact(text: str) -> str:
    for pattern in _env_secret_patterns():
        text = pattern.sub(_REDACTED, text)
    text = _URL_USERINFO_RE.sub(f"//{_REDACTED}@", text)
    text = _BARE_USERINFO_RE.sub(f"{_REDACTED}@", text)
    text = _QUERY_STRING_RE.sub(f"?{_REDACTED}", text)
    text = _AUTH_SCHEME_RE.sub(lambda m: f"{m.group(1)} {_REDACTED}", text)
    return _CREDENTIAL_PARAM_RE.sub(lambda m: f"{m.group(1)}{m.group(2)}{_REDACTED}", text)


def _cap(text: str) -> str:
    """Cap to the field limit, marker included, never cutting inside a ``<redacted>``."""
    if len(text) <= WARMUP_SEED_CAUSE_FIELD_MAX_CHARS:
        return text
    cut = WARMUP_SEED_CAUSE_FIELD_MAX_CHARS - len(_TRUNCATED)
    for marker in re.finditer(re.escape(_REDACTED), text):
        if marker.start() < cut < marker.end():
            cut = marker.start()
    return text[:cut] + _TRUNCATED


def _clean_field(value: object) -> str:
    """Bound, normalize, redact, cap; idempotent.

    Cut to a small bound before ANY regex (hostile bodies), dropping the final partial
    token so half a secret is never shown.
    """
    raw = str(value)
    coarse = WARMUP_SEED_RAW_FIELD_MAX_CHARS * 4
    truncated = len(raw) > coarse
    text = _normalize(raw[:coarse])
    if truncated or len(text) > WARMUP_SEED_RAW_FIELD_MAX_CHARS:
        text = text[:WARMUP_SEED_RAW_FIELD_MAX_CHARS].rpartition(" ")[0]
        truncated = True
    text = _redact(text)
    return _cap(text + _TRUNCATED if truncated else text)


def _cause_message(cause: BaseException) -> str:
    """``code=<c> msg=<m>`` from a typed venue fault's JSON body, else ``""``."""
    if not isinstance(cause, _TEXT_BEARING_CAUSES):
        return ""
    text = str(cause)
    brace = text.find("{")
    if brace < 0:
        return ""
    # Boundary adapter: the venue body is untrusted text that may or may not be JSON.
    try:
        body, _ = json.JSONDecoder().raw_decode(text, brace)
    except json.JSONDecodeError:
        return ""
    if not isinstance(body, dict) or "code" not in body or "msg" not in body:
        return ""
    return f"code={_clean_field(body['code'])} msg={_clean_field(body['msg'])}"


@dataclass(frozen=True)
class WarmupFetch:
    """The warmup history request that failed: one (instrument, frequency) window."""

    instrument_id: str
    frequency: str
    endpoint: str
    start: datetime
    end: datetime
    declared_bars: int


class WarmupSeedError(RuntimeError):
    """A warmup history fetch for one (instrument, frequency) failed; raise ``from cause``."""

    def __init__(self, fetch: WarmupFetch, cause: BaseException) -> None:
        instrument_id = fetch.instrument_id
        frequency = fetch.frequency
        endpoint = fetch.endpoint
        start = fetch.start
        end = fetch.end
        declared_bars = fetch.declared_bars
        self.instrument_id = instrument_id
        self.frequency = frequency
        self.venue = instrument_id.split(":", 1)[0]
        self.endpoint = endpoint
        self.start = start
        self.end = end
        self.declared_bars = declared_bars
        self.http_status = _http_status(cause)
        self.request_path = _request_path(cause)
        self.cause_type = stored_class_name(cause)
        self.cause_message = _cause_message(cause)
        detail = f": {self.cause_message}" if self.cause_message else ""
        super().__init__(
            f"Realtime warmup failed for {instrument_id} @ {frequency} "
            f"(venue={self.venue} endpoint={endpoint} "
            f"request_path={self.request_path or 'none'} "
            f"http_status={self.http_status if self.http_status is not None else 'none'} "
            f"start={start.isoformat()} end={end.isoformat()} "
            f"declared_warmup_bars={declared_bars}) "
            f"cause={self.cause_type}{detail}; "
            "refusing to start with empty source-of-truth history"
        )


def _http_status(cause: BaseException) -> int | None:
    if isinstance(cause, (TransientVenueError, VenueHTTPError)):
        return cause.http_status
    exchange = require_warmup_cause_readers().http_exchange(cause)
    return None if exchange is None else exchange.status


def _request_path(cause: BaseException) -> str | None:
    exchange = require_warmup_cause_readers().http_exchange(cause)
    if exchange is None or not exchange.url:
        return None
    return "/".join(
        _REDACTED if _TOKEN_SEGMENT_RE.fullmatch(segment) else segment
        for segment in urlsplit(exchange.url).path.split("/")
    )
