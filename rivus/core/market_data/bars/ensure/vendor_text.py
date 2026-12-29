"""Vendor/exception text made safe for a log field, a stored detail or a skip row (standing order
13).

Vendor text (a transport error echoing a request, a response body) can carry a credential in many
forms. ``redact_vendor_text`` first normalises (NFKC) and removes/blanks every control, bidi and
zero-width character, so no separator trick can hide or reassemble a credential, then applies a
fixed pipeline of linear regex passes. Every replacement matches its own pattern, so redacting
twice changes nothing but a re-matched ``?[query removed]`` marker, which only ever over-redacts.

Rules, in order:

1. URL userinfo ``//user:pw@host`` (up to the LAST ``@`` before the first ``/ ? #``).
2. Everything after the host of an absolute URL (path, query, fragment); scheme and host stay.
3. A query string (``?``, ``%3F`` or double-encoded ``%253F``) and a ``#fragment``, up to the next
   whitespace, so a quote in a value cannot end the match early.
4. A Telegram-style `</|%2F|>bot<digits>:<token>` token (bare, `/`-led or `%2F`-led) and any ``/``
path segment of 20+ token chars.
5. ``Cookie``/``Set-Cookie`` to the end of the text; ``Authorization`` with ANY scheme word;
   other ``<name>=value`` / ``<name>: value`` / ``"<name>": "value"`` pairs whose name ends in
   secret/token/password/passwd/pwd/pass/passphrase/passcode/auth/credential/key/key_id/signature/sig/
   session/sessionid/sessid/sid/jwt/cred/creds/csrf/otp/hmac/``<password|secret|token>_hash|_value``/
   authorization_code (optional plural s; fail closed, only the ordinary words in
   ``_BENIGN_NAMES`` such as `bypass`, `compass`, `hockey`, `monkey` keep their value); an
   `Authorization: Digest ...`
   reply and a bare `Digest <name>=...` reply to the end of the text
   (separator `:`, `=`, `%3A`, `%3D` or their double-encoded `%253A`/`%253D` forms, optionally
   preceded by a JSON-escaped quote `\\"`; quoted values,
   plain or backslash-escaped, may hold spaces);
   a bare ``Bearer <token>``; a PEM block (BEGIN to END, or to the end of text) anywhere.
6. Registered secret values, verbatim.

Deliberately NOT handled (accepted limits):

* an unquoted value that itself contains spaces (`password: my secret phrase` keeps the words after
  the first);
* `Authorization: [redacted] S` (a forged marker then a space): redacting `Authorization: Bearer S
  tail` yields exactly that shape, so the tail cannot be told from a secret without breaking
  idempotence; a marker glued to the secret (`password=[redacted]S`) is redacted;
* a bare `user:pw@host` or `user@host` outside a URL;
* the names `pin`, `kid` and `sess` (judgement calls: `pin` and `kid` are ordinary identifiers, and
  `sess` would match inside `assess`), and obfuscated names such as `%74oken=S` or `token\\u003dS`;
* the exception chain (`__cause__`) a caller re-raises: it holds the raw error, only the message
  built from it is cleaned;
* a secret in free prose with no key name, no URL and not registered.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Callable, Optional, cast

from rivus.core.infra.log.redaction import mask_secret_values
from rivus.core.market_data.bars.ensure.constant import (
    HTTP_NOT_FOUND,
    HTTP_TOO_MANY_REQUESTS,
    VENDOR_TEXT_MAX_CHARS,
)
from rivus.core.market_data.closure.types import FetchFailureKind
from rivus.core.market_data.errors.code import stored_class_name
from rivus.core.market_data.fetch.errors import (
    VENDOR_ACCESS_DENIED_STATUSES,
    TransientVenueError,
    VenueHTTPError,
    is_quota_exhaustion,
    is_rate_limit_fault,
)
from rivus.core.market_data.fields.ingestion.errors import HttpStatusError

_http_status_reader: Callable[[BaseException], Optional[int]] | None = None


def set_http_status_reader(reader: Callable[[BaseException], Optional[int]]) -> None:
    """Install the reader of the HTTP status a client library's exception carries (None: none)."""
    global _http_status_reader
    _http_status_reader = reader


_USERINFO = re.compile(r"(//)[^/\s?#]*@")
_URL_PATH = re.compile(r"(://[^/\s?#]+)[/?#]\S*")
_QUERY = re.compile(r"(?:\?|%3[Ff]|%253[Ff])(?!\[query removed\])\S+")
_FRAGMENT = re.compile(r"#(?!\[fragment-removed\])\S+")
# A name starts at a word boundary, or right after any percent-escape (``bypass%3Dcookie%3Dx``,
# ``a%26cookie%3Dx``, ``a%20bearer x``).
_NAME_START = r"(?:(?<![\w-])|(?<=%[0-9A-Fa-f]{2})|(?<=%25[0-9A-Fa-f]{2}))"
_BOT_TOKEN = re.compile(r"(?i)(?<![\w-])(/|%2F)?bot\d+:[^\s/]+")
_OPAQUE_SEGMENT = re.compile(r"/[\w:.~%+=-]{20,}")
# An idempotence marker is skipped only when a delimiter or the end follows it; ``[redacted]S``
# keeps ``S`` in play.
_NOT_MARKER = r"(?!\[redacted\](?![^\s,;&\"')\]}]))"
# A quoted value runs to its closing quote; an escaped quote (``\\"`` / ``\\'``) or backslash inside
# it
# does not end it, so no tail of the secret survives; an unterminated quote redacts to the end of
# the line. The JSON-escaped form ``\\"...\\"`` ends at the
# next bare ``\\"`` and holds ``\\\\``, ``\\\\\\"`` and other non-backslash characters.
_VALUE = (
    _NOT_MARKER + r"(?:\\\"(?:\\\\\\\"|\\\\|[^\\])*?\\\""
    r"|\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*'|\"[^\n]*|'[^\n]*|[^\s,;]+)"
)
_SEPARATOR = r"(\\?\"?'?(?:%2[27])?\s*(?:[:=]|%3[AaDd]|%253[AaDd])\s*)"
_COOKIE = re.compile(
    r"(?i)" + _NAME_START + r"((?:set-)?cookie)" + _SEPARATOR + r"(?!\[redacted\])\S.*"
)
_AUTHORIZATION = re.compile(
    r"(?i)"
    + _NAME_START
    + r"((?:proxy-)?authorization)"
    + _SEPARATOR
    # A Digest reply carries its proof in ``response=`` among comma-separated pairs: all of it goes.
    + r"(?!\[redacted\])(?:digest\b.*|\"[^\"]*\"|'[^']*'|[^\s,;]+(?:\s+[^\s,;]+)?)"
)
_DIGEST = re.compile(r"(?i)" + _NAME_START + r"(digest)\s+(?!\[redacted\])\w+\s*=.*")
# Fail closed: a name ENDING in a credential word is redacted (``clientsecret``, ``mykey``,
# ``userpwd``,
# ``xauth``, ``PHPSESSID``, ``key_id``). The few ordinary words that merely end in one are listed in
# ``_BENIGN_NAMES`` and keep their value; an unknown name is therefore redacted, never exposed.
_CREDENTIAL_NAME = (
    r"[\w-]*(?:secret|token|password|passwd|pwd|pass|passphrase|passcode|auth|credential|key|key[_-]?id"
    r"|signature|sig|session[_-]?id|sessid|session|sid|jwt|creds?|csrf|otp|hmac"
    r"|(?:password|secret|token)[_-]?(?:hash|value)|authorization[_-]?code)s?"
)
_BENIGN_NAMES = frozenset(
    {
        "bypass", "compass", "encompass", "overpass", "underpass", "surpass", "trespass",
        "hockey", "monkey", "donkey", "turkey", "jockey", "whiskey", "lackey", "mickey",
    }
)  # fmt: skip
_CREDENTIAL_HEAD = re.compile(rf"(?i){_NAME_START}({_CREDENTIAL_NAME})" + _SEPARATOR)
_PAIR_VALUE = re.compile(_VALUE)
_ENCODED_SEPARATOR_END = re.compile(r"%(?:25)?3[AaDd]\s*$")
_PEM_BLOCK = re.compile(r"-----BEGIN [A-Z0-9 ]+-----(?:.*?-----END [A-Z0-9 ]+-----|.*)")
_BEARER = re.compile(
    r"(?i)" + _NAME_START + r"(bearer)\s*" + _NOT_MARKER + r"(?:bearer\s+)*[^\s,;]+"
)


def _redact_credential_pairs(text: str) -> str:
    """Redact the value of every credential-named ``name<sep>value`` pair, in one linear pass.

    A name that is exactly an ordinary word (``bypass``, ``hockey``) keeps its value, but the scan
    resumes right after its separator, so a credential inside that value (``hockey=1&api_key=S``)
    is still found. Any other name ending in a credential word (``mybypass``, ``a-hockey``) is
    redacted: only the exact words in ``_BENIGN_NAMES`` are exempt.
    """
    out: list[str] = []
    pos = 0
    while head := _CREDENTIAL_HEAD.search(text, pos):
        name, separator = head.group(1), head.group(2)
        lowered = name.lower()
        if lowered in _BENIGN_NAMES or lowered.removesuffix("s") in _BENIGN_NAMES:
            # Resume inside an encoded separator (``%3D``): the lookbehind must see the ``%``, not
            # the ``D``, or the credential name after it would be skipped.
            encoded = _ENCODED_SEPARATOR_END.search(separator)
            resume = head.end() - len(encoded.group()) + 1 if encoded else head.end()
            out.append(text[pos:resume])
            pos = resume
        elif value := _PAIR_VALUE.match(text, head.end()):
            if _CREDENTIAL_HEAD.match(text, head.end(), value.end()):
                # The value is itself ``name<sep>``: keep it and rescan, the secret follows it.
                out.append(text[pos : head.end()])
                pos = head.end()
                continue
            out.append(f"{text[pos : head.start()]}{name}{separator}[redacted]")
            pos = value.end()
        else:
            out.append(text[pos : head.end()])
            pos = head.end()
    out.append(text[pos:])
    return "".join(out)


def blank_control_characters(text: str) -> str:
    """``text`` NFKC-normalised, format characters (zero-width, bidi) removed, other non-printables
    as spaces."""
    normalised = unicodedata.normalize("NFKC", text)
    return "".join(
        "" if unicodedata.category(c) == "Cf" else c if c.isprintable() else " " for c in normalised
    )


def redact_vendor_text(text: str) -> str:
    """``text`` made control-free with credentials, URL parts and registered secrets removed."""
    text = blank_control_characters(text)
    text = _USERINFO.sub(r"\1[userinfo-removed]@", text)
    text = _URL_PATH.sub(r"\1/[path-removed]", text)
    text = _QUERY.sub("?[query removed]", text)
    text = _FRAGMENT.sub("#[fragment-removed]", text)
    text = _BOT_TOKEN.sub(r"\1[segment-removed]", text)
    text = _OPAQUE_SEGMENT.sub("/[segment-removed]", text)
    text = _PEM_BLOCK.sub("[pem-removed]", text)
    text = _BEARER.sub(r"\1 [redacted]", text)
    text = _COOKIE.sub(r"\1\2[redacted]", text)
    text = _AUTHORIZATION.sub(r"\1\2[redacted]", text)
    text = _DIGEST.sub(r"\1 [redacted]", text)
    text = _redact_credential_pairs(text)
    return mask_secret_values(text)


def clean_vendor_text(text: str) -> str:
    """Redacted, control-free ``text`` capped at ``VENDOR_TEXT_MAX_CHARS`` (cap applied last)."""
    return redact_vendor_text(text)[:VENDOR_TEXT_MAX_CHARS]


def transport_label(cause: BaseException) -> str:
    """Exception type and HTTP status of ``cause`` only: its text can carry URLs and vendor text."""
    if isinstance(cause, (VenueHTTPError, TransientVenueError)) and cause.http_status is not None:
        return f"{stored_class_name(cause)} HTTP {cause.http_status}"
    if _http_status_reader is None:
        raise RuntimeError(
            "http status reader is not installed; "
            "the program's start-up code must install it "
            "(rivus.adapters.local.bootstrap.compose_local does)"
        )
    status = _http_status_reader(cause)
    if status is not None:
        return f"{stored_class_name(cause)} HTTP {status}"
    return stored_class_name(cause)


def _http_status(cause: BaseException) -> Optional[int]:
    if issubclass(type(cause), (VenueHTTPError, TransientVenueError, HttpStatusError)):
        status = cast(VenueHTTPError | TransientVenueError | HttpStatusError, cause).http_status
        if status is not None:
            return status
    return None if _http_status_reader is None else _http_status_reader(cause)


def fetch_failure_kind(cause: BaseException) -> FetchFailureKind:
    """The closed reason a fetch raised ``cause``: throttle, quota, auth, unknown symbol, a venue
    refusal or outage, else a plain venue error."""
    if is_quota_exhaustion(cause):
        return FetchFailureKind.QUOTA_EXHAUSTED
    status = _http_status(cause)
    if is_rate_limit_fault(cause) or status == HTTP_TOO_MANY_REQUESTS:
        return FetchFailureKind.RATE_LIMITED
    if status in VENDOR_ACCESS_DENIED_STATUSES:
        return FetchFailureKind.AUTH
    if status == HTTP_NOT_FOUND:
        return FetchFailureKind.UNKNOWN_SYMBOL
    if issubclass(type(cause), VenueHTTPError):
        return FetchFailureKind.VENUE_REJECTED
    if issubclass(type(cause), (TransientVenueError, ConnectionError, TimeoutError)):
        return FetchFailureKind.VENUE_UNAVAILABLE
    return FetchFailureKind.VENUE_ERROR
