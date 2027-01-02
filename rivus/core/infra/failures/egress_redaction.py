"""Egress redaction policy for free-form text: secret-shaped values, storage locations, hosts.

The one redaction policy for exception and log text that may leave the process (a job ``error``
shown to a tenant, an engine log tail, a captured failure summary). Pure (stdlib only), so the
framework and the application share it. It names the cloud storage and internal host suffixes
(AWS, Azure, GCS, R2) it masks; callers import it from here.
"""

from __future__ import annotations

import importlib
import importlib.util
import ipaddress
import re
import string
import sys
import unicodedata
from functools import lru_cache
from typing import Final

from rivus.core.infra.process.state import ProcessCache

STATUS_LOG_TAIL_MAX_CHARS = 4000
# Keyword=value / keyword: value secrets, with optional quoting and whitespace
# around the separator. Deliberately uses [ \t] rather than \s: \s crosses
# newlines and would swallow the next log line's first token.
#
# Prefix/suffix word-joins are deliberately restricted to underscore/dash
# separators (e.g. "AWS_SECRET_ACCESS_KEY", "my_password_hash") rather than
# arbitrary letters: an unrestricted suffix like `[A-Za-z0-9_-]*` also matches
# INSIDE ordinary English/CamelCase words that merely contain a keyword
# substring -- e.g. "botocore.exceptions.NoCredentialsError: Unable to locate
# credentials" would have its own "Unable" swallowed as a bogus redacted
# value, since "NoCredentialsError:" looks exactly like a "keyword:" prefix
# once "Error" is allowed to tack onto "Credentials" with no separator. A
# bare pluralizing "s" is allowed directly (no separator needed) so
# "credentials=..."/"tokens=..." still match.
#
# The prefix/suffix repetitions are bounded to {0,4} rather than left
# unbounded: `(?:[A-Za-z0-9]+[_-])*` composed with the alternation that
# follows it is quadratic on long underscore/dash-joined runs (each
# `[A-Za-z0-9]+` can itself backtrack character-by-character, and the outer
# `*` retries every split point on failure) -- a 39KB run of underscore-joined
# identifiers took ~14.5s to redact. Real env-var names like
# `AWS_SECRET_ACCESS_KEY` or `RIVUS_<VENUE>_API_KEY` need at most 1-2
# prefix/suffix segments, so {0,4} is generous headroom with zero behavioral
# change for any real secret shape.
#
# The inner `[A-Za-z0-9]+` is ALSO bounded, to `{1,64}`: bounding only the
# outer `{0,4}` repeat does not close the quadratic blowup -- a long run with
# NO `_`/`-` separators at all (e.g. 40KB of plain "a" characters) still
# forces each `[A-Za-z0-9]+` attempt to scan-then-backtrack across the whole
# remaining string once per candidate start position, which `re.sub` retries
# at every offset -- O(n) backtrack work x O(n) start positions = O(n^2),
# independent of the outer repeat count. No real env-var segment
# (`AWS`, `SECRET`, `ACCESS`, a venue name, ...) approaches 64 characters, so
# this has zero behavioral change for any real secret shape.
_KEYWORD = (
    r"(?:[A-Za-z0-9]{1,64}[_-]){0,4}(?:api[_-]?key|access[_-]?key|account[_-]?key"
    r"|shared[_-]?access[_-]?signature|secrets?|tokens?|passwords?|passwd"
    r"|passphrases?|credentials?|private[_-]?keys?)(?:[_-][A-Za-z0-9]{1,64}){0,4}"
)
# Signature names, word-anchored and suffix-free so ordinary diagnostics survive
# (``design``, ``assign``, ``sign_flip``, ``sig_threshold``, ``Position sign``):
# ``sig``/``signature(s)`` alone or after ``x_``-style prefix segments, and ``sign``
# only after a prefix segment (``api_sign``, ``OK-ACCESS-SIGN``). Matched against a
# WHOLE word run, never from inside one.
_SIGNATURE_KEYWORD_RE = re.compile(
    r"(?i)(?:[A-Za-z0-9]{1,64}[_-]){0,4}(?:sig|signatures?)|(?:[A-Za-z0-9]{1,64}[_-]){1,4}sign"
)
# ``keyword<sep>value`` redaction, linear in the input. Matching ``_KEYWORD`` with
# ``re.sub`` retried its prefix/suffix combinations at EVERY offset, so a log of
# ``secret_secret_...`` took ~10 s per MB. Instead, each maximal word run that is
# directly followed by a separator is found once (possessive, no backtracking), and
# only that run's tail is checked for a keyword ending at the separator; the value
# is matched only after a keyword is found. For ``_KEYWORD`` the leftmost start
# wins and the value is consumed exactly as before, so the output is identical to
# the former ``re.sub`` (pinned by a regression corpus and a fuzz oracle in tests).
_KEYWORD_FULL_RE = re.compile(rf"(?i){_KEYWORD}")
# Longest possible _KEYWORD match: 4 prefix segments, the longest keyword
# ("private_keys"), 4 suffix segments.
_KEYWORD_MAX_CHARS = 4 * 65 + len("private_keys") + 4 * 65
# ``(?i)`` matters even on a case-free class: under IGNORECASE ``[A-Za-z]`` also
# matches the Unicode case-fold partners ``ſ`` (U+017F) and ``K`` (U+212A), exactly
# as ``_KEYWORD`` does, so ``paſsword=...`` is one word run here too.
# Separators: ``=``/``:`` as before, plus ``:=``, ``=>`` and ``->`` (with spaces
# around them main matched only their first character and left the value).
_KV_SEPARATOR = r"[\"']?[ \t]*(?::=|=>|->|[=:])[ \t]*[\"']?"
# A word run directly followed by a separator. It ends in a letter, digit or ``_``
# (a keyword always does), so the ``-`` of ``->`` is never swallowed into the word.
# Linear: a run can only start where the previous character is not a word char.
_KV_NAME_RE = re.compile(rf"(?i)(?<![A-Za-z0-9_-])([A-Za-z0-9_-]*[A-Za-z0-9_])(?={_KV_SEPARATOR})")
# The value run is deliberately UNBOUNDED: a bound would stop short of a long secret
# and leave its tail in the log.
# Value ends at ASCII whitespace, a comma or a quote. Main used ``\s``, which also
# stopped at NBSP/NEL/U+2028 and left a secret's tail after one of those raw; for
# ASCII text without a bare ``\r`` the two are identical.
# A bare ``\r`` (not followed by ``\n``) continues the value: a carriage return
# inside a line (progress output, ``password=abc\rdef``) does not end the secret.
_KV_SEPARATOR_VALUE_RE = re.compile(rf"({_KV_SEPARATOR})((?:[^ \t\n\r\f\v,'\"]|\r(?!\n))++)")
# Log text is also redacted in a normalized view (NFKC, ANSI escapes and Unicode
# format characters removed, %XX / \uXXXX escapes of name characters decoded), so
# ``ｐａｓｓｗｏｒｄ=``, ``pass\x1b[0mword=``, ``pass\u200bword=`` and
# ``"pass\u0077ord":`` are recognised like ``password=``.
_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]|\x1b[@-Z\\-_]")
# Unicode category Cf (format: zero-width, bidi, soft hyphen, ...) plus NUL. A test
# pins this to cover every Cf code point the running interpreter knows.
_FORMAT_CHARS_RE = re.compile(
    "[\x00\u00ad\u0600-\u0605\u061c\u06dd\u070f\u0890-\u0891\u08e2\u180e\u200b-\u200f"
    "\u202a-\u202e\u2060-\u2064\u2066-\u206f\ufeff\ufff9-\ufffb\U000110bd\U000110cd"
    "\U00013430-\U0001343f\U0001bca0-\U0001bca3\U0001d173-\U0001d17a\U000e0001"
    "\U000e0020-\U000e007f]"
)
_ESCAPED_CHAR_RE = re.compile(r"%([0-9A-Fa-f]{2})|\\u([0-9A-Fa-f]{4})")
_DECODABLE_NAME_CHARS = frozenset(string.ascii_letters + string.digits + "_-=:\"'")
# Only redact a "Bearer <value>" / "Basic <value>" pair when <value> looks
# token-shaped, not any 8+-char word: a plain English sentence like "Bearer
# authentication is required for this endpoint." must not have "authentication"
# redacted. Token-shaped: a digit or one of ``._~+/=-`` (JWTs, API keys), or mixed
# case past the first letter (base64 of ``user:pass`` such as ``dXNlcjpwYXNz``).
_BEARER_RE = re.compile(r"(?i)((?:bearer|basic)[ \t]+)([A-Za-z0-9._~+/\-]{8,}={0,2})")
_BEARER_TOKEN_SHAPE_RE = re.compile(r"[0-9._~+/=-]")
_UPPER_RE = re.compile(r"[A-Z]")
_LOWER_RE = re.compile(r"[a-z]")
_AKID_RE = re.compile(r"\b((?:AKIA|ASIA)[0-9A-Z]{16})\b")
# The user part may hold one ``@`` (``user@example.com:pass@host``).
_URL_AUTH_RE = re.compile(r"(://[^/\s:@]+(?:@[^/\s:@]+)?:)([^/\s@]+)(@)")
# Bare URL query parameter ``?key=...`` / ``&key=...`` (case-insensitive), stopping at
# query, fragment, whitespace, quote, or closing paren/bracket delimiters while leaving
# canonical redacted markers intact and consuming non-canonical/repeated marker prefixes.
_URL_KEY_PARAM_RE = re.compile(
    r"([?&](?i:key)=)(?!\[REDACTED[A-Z-]*\](?:$|[&#\s'\")\]]))"
    r"(?:(?:\[(?i:redacted)[A-Za-z0-9_:-]*\])+[^&#\s'\")\]]*|[^&#\s'\")\]]+)"
)
# Bare token shapes (5f2d). Linear by construction: every body class excludes the
# separator the next element needs, a repeat only starts at a fixed literal prefix, and
# the JWT header is length-bounded because it has no lookbehind to stop re-scans.
# Distinctive prefixes (``sk-ant-``, ``gh[pousr]_``, ``github_pat_``, ``eyJ``) carry NO
# lookbehind, so a token glued to a word (``Xghp_...``, ``\nghp_...``) is still hidden.
# ``sk-(ant|proj|svcacct|admin)-`` + 12 body chars after the prefix (``_`` and ``-``
# allowed in the body).
_SK_PREFIXED_RE = re.compile(r"sk-(?:ant|proj|svcacct|admin)-[A-Za-z0-9_-]{12,}")
# Stripe secret (sk_), restricted (rk_) keys and webhook signing secrets (whsec_).
# Publishable pk_ keys are public by design and intentionally not matched.
_STRIPE_KEY_RE = re.compile(r"(?:[sr]k_(?:live|test)_[A-Za-z0-9]{10,}|whsec_[A-Za-z0-9]{16,})")
# Generic ``sk-`` + 32+ alphanumerics that mix digits AND letters (``sk-learn-...`` and
# hyphenated prose words stop at their first ``-``). Needs a boundary, but a literal
# ``\n``/``\t``/``\r`` escape counts as one (JSON-escaped log lines).
_SK_KEY_RE = re.compile(r"(?:(?<![A-Za-z0-9])|(?<=\\[ntr]))sk-[A-Za-z0-9]{32,}")
_DIGIT_RE = re.compile(r"[0-9]")
_LETTER_RE = re.compile(r"[A-Za-z]")
# JWT: ``eyJ`` + header (8-200 chars), payload (8+), signature (may be empty: unsigned).
_JWT_RE = re.compile(r"eyJ[A-Za-z0-9_-]{8,200}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]*")
# GitHub tokens: classic ``gh[pousr]_`` are 36 chars (30+ accepted); fine-grained
# ``github_pat_`` are 82 (22+ accepted).
_GITHUB_TOKEN_RE = re.compile(r"gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{22,}")
# Per-job store token (rivus_mint_job_grant): two UUIDs back to back, no separator. A lone
# UUID (a job id) never matches. Readers in the server see no process env to compare against, so
# this shape is how a token that reached a Batch log is caught.
_JOB_TOKEN_RE = re.compile(
    r"(?<![0-9A-Za-z-])(?:[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}){2}(?![0-9A-Za-z-])"
)
# URL userinfo WITHOUT a password (``https://<token>@host``): only 16+ chars, so
# ``ssh://git@host`` stays readable; scp-style ``git@host:`` has no ``://`` at all.
_URL_USERINFO_RE = re.compile(r"(://)[^/\s:@]{16,}(@)")
_PEM_RE = re.compile(
    r"-----BEGIN[^-]*PRIVATE KEY(?: BLOCK)?-----.*?(?:-----END[^-]*PRIVATE KEY(?: BLOCK)?-----|\Z)",
    re.S,
)
# Credentials written in prose (de1d): "db password is hunter2", "the api key: abc",
# "token was XYZ", "pwd=x". RULE: the value directly after a credential keyword
# joined to it by ``is|was|are|were|equals|as``, ``[is|was|been] set|changed|updated|
# reset|rotated to`` or ``:|=|:=|=>|->`` is redacted; the keyword stays. One article
# after a verb joiner is skipped ("password is a X"). The keyword must be a whole word
# (``_``/``-`` joins allowed: DB_PASSWORD, api_key_v2), and only a short
# ``for|of <1-5 words>`` qualifier may sit between it and the joiner ("the password for
# the admin account is X"). Any other word after the keyword makes it a noun phrase,
# which stays readable: "token count is 5", "password reset requested", "the password
# policy requires 12 chars", and "secret santa is on friday" (``santa`` is not a
# joiner, so nothing names a secret value). Up to two line breaks are allowed around
# the joiner; ``: is``/``= was`` count as one joiner. Quotes may be JSON-escaped
# (``\"``): an escaped-open value ends at the next escaped quote, a bare-quoted one at
# the next bare quote (it may contain ``\"``), an unquoted one at whitespace/comma/quote.
# A value that is a status word ("password is incorrect", "token was expired") is left alone; any
# other word is redacted, so ambiguity resolves toward redaction. Linear: every run is
# possessive and every repeat bounded. Not covered (residual): a secret behind more
# than one word ("password is correct horse X"), possessives ("the token's value is
# X"), and non-Latin lookalike letters (Cyrillic ``а``), which NFKC does not fold.
_PROSE_LINE_GAP = r"[ \t\x0b\x0c]*+(?:(?:\r\n?|[\n\x85\u2028\u2029])[ \t\x0b\x0c]*+){0,2}+"
_PROSE_QUOTE = r"\\?[\"']"
_PROSE_SECRET_RE = re.compile(
    r"(?i)(?<![A-Za-z0-9])"
    r"(?:passwords?|passwd|pwd|passphrases?|passcodes?|secret[ _-]?keys?|secrets?|tokens?"
    r"|api[ _-]?keys?|access[ _-]?keys?|account[ _-]?keys?|shared[ _-]?access[ "
    r"_-]?signatures?|private[ _-]?keys?|credentials?|auth|bearer)"
    r"(?:[_-][A-Za-z0-9]{1,64}+){0,4}(?![A-Za-z0-9])"
    r"(?:[ \t]++(?:for|of)(?:[ \t]++[A-Za-z0-9_.-]{1,64}+){1,5})?"
    rf"(?:{_PROSE_QUOTE})?"
    rf"(?:(?=\s){_PROSE_LINE_GAP}"
    rf"(?:(?:(?:is|was|been)[ \t]++)?(?:set|changed|updated|reset|rotated)(?=\s){_PROSE_LINE_GAP}to"
    r"|is|was|are|were|equals?)(?![A-Za-z0-9_])"
    r"(?:[ \t]*+[:=]|[ \t]++(?:a|an|the)(?![A-Za-z0-9_]))?"
    rf"|(?=\s){_PROSE_LINE_GAP}as(?![A-Za-z0-9_])"
    rf"|{_PROSE_LINE_GAP}(?::=|=>|->|[=:])(?:[ \t]++(?:is|was)(?=[ \t]))?)"
    rf"{_PROSE_LINE_GAP}"
    r"(?:\\[\"']((?:[^\"'\\\n]|\\(?![\"']))++)"
    r"|[\"']((?:\\.|[^\"'\\\n])++)"
    r"|([^\s,'\"]++))"
)
_REDACTION_MARKER_RE = re.compile(r"\[REDACTED[A-Z-]*\]")
_PROSE_NON_SECRET_VALUES = frozenset(
    {
        "a", "an", "the", "not", "no", "none", "null", "nil", "empty", "blank", "missing",
        "invalid", "incorrect", "wrong", "expired", "required", "needed", "set", "unset",
        "ok", "valid", "correct", "revoked", "changed", "updated", "rotated", "reset",
        "present", "absent", "too", "being", "been", "also", "still", "now", "disabled",
        "enabled", "configured", "provided", "available", "unavailable", "unknown",
        "undefined", "true", "false", "rejected", "accepted", "denied", "weak", "short",
        "failed", "down", "stored", "of", "in", "on", "at", "to", "for", "from", "by",
        "with", "here", "there", "used", "sent", "received", "generated", "found",
        "same",
    }
)  # fmt: skip


def _redact_prose_secret(match: re.Match[str]) -> str:
    group = next(i for i in (1, 2, 3) if match.group(i) is not None)
    value = match.group(group)
    # A value that is exactly a marker was hidden by an earlier rule; a quoted value that
    # only STARTS with one ("'[REDACTED] words'") still carries the secret's tail.
    if _REDACTION_MARKER_RE.fullmatch(value) or (
        value.rstrip(".!?;:)").lower() in _PROSE_NON_SECRET_VALUES
    ):
        return match.group(0)
    return f"{match.string[match.start() : match.start(group)]}[REDACTED]"


def _redact_bearer_if_token_shaped(match: re.Match[str]) -> str:
    token = match.group(2)
    if _BEARER_TOKEN_SHAPE_RE.search(token) or (
        _LOWER_RE.search(token) and _UPPER_RE.search(token, 1)
    ):
        return f"{match.group(1)}[REDACTED]"
    return match.group(0)


def _redact_sk_key_if_key_shaped(match: re.Match[str]) -> str:
    body = match.group(0)[len("sk-") :]
    if _DIGIT_RE.search(body) and _LETTER_RE.search(body):
        return "[REDACTED]"
    return match.group(0)


def redact_and_cap_log_tail(log_text: str, max_chars: int = STATUS_LOG_TAIL_MAX_CHARS) -> str:
    """Apply the egress disclosure policy for free-form engine/process log text."""
    if max_chars <= 0:
        raise ValueError(f"max_chars must be positive, got {max_chars}")
    redacted = redact_log_text(log_text)
    if len(redacted) <= max_chars:
        return redacted
    prefix = "[...truncated]\n"
    if max_chars <= len(prefix):
        return redacted[-max_chars:]
    return prefix + redacted[-(max_chars - len(prefix)) :]


def redact_log_text(log_text: str) -> str:
    """The redaction half of :func:`redact_and_cap_log_tail`, without the cap.

    For log readers that already bound what they return (the worker's tail/offset
    log endpoints) and must keep their byte-offset contract. Redacts the raw
    text, then a normalized view of the result (see ``_normalize_log_text``), so a
    secret is caught in either spelling; the returned text is the normalized one.
    Bare token shapes are matched only on the normalized view (see
    :func:`_redact_token_shapes`).
    """
    normalized = _normalize_log_text(_redact_once(log_text))
    return _redact_token_shapes(_redact_once(normalized))


# Storage locations: object-store
# URLs (``s3://`` family, ``https://`` hosts on S3 / Azure storage / GCS), result-store keys under
# ``backtest_results/`` and worker-local scratch paths name infrastructure a tenant has no use for.
# ``://`` as it appears raw, JSON-escaped (``:\/\/``) or percent-encoded (``:%2F%2F``); a body
# runs to whitespace/quote/bracket and stops at a literal ``\n``/``\t``/``\r`` escape so a
# JSON-escaped line break after the location does not swallow the next line.
# Any run of backslashes may precede ``/`` (JSON-wrapped once per layer); ``\x2f`` / ``\u002f``
# are the literal escape spellings of ``/`` (``\U0000002f`` too, any case).
# ``\*/`` backtracks once per start, so it stays linear.
_SLASH = r"(?:\\*/|\\+(?:x2f|u002f|U0000002f)|%2F)"
_LOCATION_BODY = r"(?:\\(?![ntr])|[^\s'\"<>)\]\\])*"
# One separator character: ``/``, ``\`` (also covers the JSON-escaped ``\/``) or its percent
# form. Two or more follow a scheme, so ``https:\\host``, ``https:/\host`` and
# ``https://\host`` all match.
_SEP_CHAR = r"(?:\\(?:x2f|u002f|U0000002f)|[/\\]|%2F|%5C)"
_DOT = r"(?:\.|%2E)"
# Userinfo before the host: any text without a separator (a line break inside it still counts),
# up to the last ``@`` (or ``%40``) before the host, so ``a@b@host``, ``user:pw@``, ``u%2fx@`` and
# ``u%252F@`` all match. The 256-character cap keeps each ``https:`` start's scan bounded (linear
# overall); ``@`` is the delimiter, and a ``/`` before it ends the userinfo
# (``https://evil.com/x@s3...`` is a path).
_USERINFO = r"(?:[^/\\]{0,256}(?:@|%40))?"
# Past the cap the host cannot be checked in bounded time, so an authority of more than 256
# characters with no separator is masked whole (to the next separator, then the usual body):
# no real host is that long, and a match consumes its run, so a failure never rescans it.
_OVERLONG_AUTHORITY = r"[^/\\]{257,}"
_INTERNAL_HOST_SUFFIXES = (
    ".vault.azure.net",
    ".database.azure.com",
    ".redis.cache.windows.net",
    ".batch.azure.com",
    ".azurecontainerapps.io",
    ".cloudapp.net",
    ".cluster.local",
)
_HOST_SUFFIXES = (
    "amazonaws.com",
    ".core.windows.net",
    ".core.chinacloudapi.cn",
    ".core.usgovcloudapi.net",
    "storage.googleapis.com",
    "storage.cloud.google.com",
    ".r2.cloudflarestorage.com",
    ".blob.storage.azure.net",
    *_INTERNAL_HOST_SUFFIXES,
)
_HOST_SUFFIX = "|".join(re.escape(h).replace(r"\.", _DOT) for h in _HOST_SUFFIXES)
# ``.internal`` must end the host name (``internalrevenue.com`` is someone's public domain).
_DOT_INTERNAL = rf"{_DOT}internal(?![A-Za-z0-9_-]|\.[A-Za-z0-9])"
_STORAGE_URL_RE = re.compile(
    rf"(?:s3a?|abfss?|wasbs?|gs|file|ssh|sftp|az|hdfs|r2):{_SEP_CHAR}{{2,}}{_LOCATION_BODY}"
    rf"|https?:{_SEP_CHAR}{{2,}}(?:{_USERINFO}(?:[A-Za-z0-9-]|{_DOT})*(?:{_HOST_SUFFIX}|{_DOT_INTERNAL})"
    rf"|{_OVERLONG_AUTHORITY}){_LOCATION_BODY}",
    re.IGNORECASE,
)
# Internal service hosts named without a URL scheme (``connect to x.postgres.database.azure.com``)
# and private-range IPv4 addresses (a bare address and port): infrastructure a tenant has no use
# for. The host run starts only at a label boundary, so the scan is linear.
_INTERNAL_SUFFIX = "|".join(re.escape(h).replace(r"\.", _DOT) for h in _INTERNAL_HOST_SUFFIXES)
_INTERNAL_HOST_RE = re.compile(
    rf"(?<![A-Za-z0-9.-])(?:[A-Za-z0-9-]+{_DOT})*[A-Za-z0-9-]+(?:{_INTERNAL_SUFFIX})(?![A-Za-z0-9-]|\.[A-Za-z0-9-])",
    re.IGNORECASE,
)
_IPV4_OCTET = r"\d{1,3}"
_IPV4_RE = re.compile(
    rf"(?<![\w.])(?P<ip>{_IPV4_OCTET}(?:{_DOT}{_IPV4_OCTET}){{3}})(?::\d{{1,5}})?(?!\w|\.\d)",
    re.IGNORECASE,
)
_PRIVATE_IPV4_NETWORKS: Final = tuple(
    ipaddress.ip_network(cidr)
    for cidr in (
        "10.0.0.0/8",
        "172.16.0.0/12",
        "192.168.0.0/16",
        "169.254.0.0/16",
        "127.0.0.0/8",
        "100.64.0.0/10",
    )
)
# Generic database DSN environment variable names. Deployment-specific setting and
# host-name patterns can be supplied by an optional ``private_egress_patterns`` sidecar.
_INTERNAL_SETTING_RE = re.compile(
    r"(?<![A-Za-z0-9_])postgres_(?:[a-z0-9]{1,30}_){0,4}dsn(?:_[a-z0-9]{1,30}){0,3}(?![A-Za-z0-9_])",
    re.IGNORECASE,
)
# Schemeless ``*.internal`` hosts: two or more labels, a hyphenated label or a port. A bare
# ``self.internal`` is an attribute and stays.
_INTERNAL_DNS_RE = re.compile(
    rf"(?<![A-Za-z0-9_.-])(?:(?:[a-z0-9-]+{_DOT}){{2,}}internal(?::\d{{1,5}})?"
    rf"|[a-z0-9]+-[a-z0-9-]*{_DOT}internal(?::\d{{1,5}})?"
    rf"|[a-z0-9]+{_DOT}internal:\d{{1,5}})(?![A-Za-z0-9_-]|\.[a-z0-9])",
    re.IGNORECASE,
)
_STORAGE_KEY_RE = re.compile(
    rf"(?<![A-Za-z0-9_])backtest_results{_SLASH}{_LOCATION_BODY}", re.IGNORECASE
)
_LOCAL_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_./-])/(?:opt/batch|mnt/batch|tmp|var/tmp|private/tmp|private/var/folders"
    r"|var/folders|data|app|home|Users)(?![A-Za-z0-9_.-])"
    r"(?:/(?:\\(?![ntr])|[^\s'\"<>:)\]\\])*)?"
)


def _mask_private_ipv4(match: re.Match[str]) -> str:
    """Mask a private-range IPv4 (with its port); a public address or a non-address stays."""
    try:
        address = ipaddress.IPv4Address(match.group("ip").replace("%2E", ".").replace("%2e", "."))
    except ipaddress.AddressValueError:
        return match.group(0)
    if any(address in network for network in _PRIVATE_IPV4_NETWORKS):
        return "[INTERNAL-HOST]"
    return match.group(0)


def _mask_local_path(match: re.Match[str]) -> str:
    """Drop the directory, keep the final segment: ``File "<dir>/strategy.py"`` stays debuggable."""
    leaf = match.group(0).rsplit("/", 1)[-1]
    return f"[LOCAL-PATH]/{leaf}" if leaf and "/" in match.group(0)[1:] else "[LOCAL-PATH]"


_EXTRA_INTERNAL_RULES_CACHE: ProcessCache[str, tuple[tuple[re.Pattern[str], str], ...]] = (
    ProcessCache("rivus.core.infra.failures.egress_redaction._EXTRA_INTERNAL_RULES_CACHE")
)


def _load_extra_internal_rules() -> tuple[tuple[re.Pattern[str], str], ...]:
    private = sys.modules.get("rivus.core.infra.failures.private_egress_patterns")
    if private is None:
        # Literal names, so static import guards follow this edge into the extension.
        if importlib.util.find_spec("rivus.core.infra.failures.private_egress_patterns") is None:
            return ()
        private = importlib.import_module("rivus.core.infra.failures.private_egress_patterns")
    rules: tuple[tuple[re.Pattern[str], str], ...] = tuple(private.EXTRA_INTERNAL_PATTERNS)
    return rules


class _ExtraInternalRulesLookup:
    """Process-cached lookup for optional private egress redaction patterns."""

    def __call__(self) -> tuple[tuple[re.Pattern[str], str], ...]:
        cached = _EXTRA_INTERNAL_RULES_CACHE.get("rules")
        if cached is not None:
            return cached
        rules = _load_extra_internal_rules()
        _EXTRA_INTERNAL_RULES_CACHE["rules"] = rules
        return rules

    def cache_clear(self) -> None:
        _EXTRA_INTERNAL_RULES_CACHE.clear()


_extra_internal_rules = _ExtraInternalRulesLookup()


def redact_job_error_text(error_text: str) -> str:
    """Egress policy for a job ``error`` shown to a tenant.

    Full detail stays in the operator-only worker log.
    """
    # Masked before AND after redact_log_text: the first pass takes a whole URL before a
    # secret-shaped query value inside it can split it, the second catches what the
    # normalization (decoding, NFKC) of the first revealed.
    # Two linear passes undo double / triple encoding so ``password%253Dx`` and ``%253A%252F``
    # reach the redaction view as ``%3D`` / ``%3A%2F``. The collapsed text is also what the
    # tenant sees (it is the returned value), so a literal ``100%25`` is shown as ``100%``.
    error_text = error_text.replace("%25", "%").replace("%25", "%")
    masked = redact_log_text(_STORAGE_URL_RE.sub("[REDACTED-STORAGE-URL]", error_text))
    masked = _STORAGE_URL_RE.sub("[REDACTED-STORAGE-URL]", masked)
    masked = _STORAGE_KEY_RE.sub("[REDACTED-STORAGE-KEY]", masked)
    masked = _INTERNAL_HOST_RE.sub("[INTERNAL-HOST]", masked)
    masked = _IPV4_RE.sub(_mask_private_ipv4, masked)
    for pattern, replacement in _extra_internal_rules():
        masked = pattern.sub(replacement, masked)
    masked = _INTERNAL_SETTING_RE.sub("[INTERNAL-SETTING]", masked)
    masked = _INTERNAL_DNS_RE.sub("[INTERNAL-HOST]", masked)
    return _LOCAL_PATH_RE.sub(_mask_local_path, masked)


def _redact_once(log_text: str) -> str:
    # Structural/specific patterns MUST run before the generic keyword=value
    # catch-all (_SECRET_VALUE_RE). _SECRET_VALUE_RE's value group stops at
    # the first whitespace, so on an input like "private_key: -----BEGIN RSA
    # PRIVATE KEY-----\n...", running it first consumes only the "-----BEGIN"
    # marker word and replaces it with "[REDACTED]" -- which deletes the one
    # token _PEM_RE anchors on, so the entire key body (everything after
    # "-----BEGIN") then passes through untouched. Same mechanism for
    # "access_token: Bearer <jwt>": the generic pass eats "Bearer" first and
    # the actual token egresses in full. Running the specific patterns first
    # means each secret is fully consumed by its own rule before the generic
    # pass ever sees it.
    redacted = _PEM_RE.sub("[REDACTED-PRIVATE-KEY]", log_text)
    redacted = _BEARER_RE.sub(_redact_bearer_if_token_shaped, redacted)
    redacted = _URL_AUTH_RE.sub(r"\1[REDACTED]\3", redacted)
    redacted = _AKID_RE.sub("[REDACTED]", redacted)
    redacted = _URL_KEY_PARAM_RE.sub(r"\1[REDACTED]", redacted)
    # Prose before keyword=value: "password: is X" must reach X before the generic
    # pass hides only "is"; the generic pass leaves an existing marker as it is.
    return _redact_secret_values(_PROSE_SECRET_RE.sub(_redact_prose_secret, redacted))


def _redact_token_shapes(text: str) -> str:
    """Bare token shapes; runs on the decoded view AFTER :func:`_redact_once`.

    Order matters twice. Tokens are matched only on the normalized text, so an escape
    inside a token (``github_pat_..\\u005f..``) cannot split it, and the keyword=value
    pass has already run: a token body may contain ``_``/``-`` and would otherwise
    swallow a glued ``_password`` keyword, leaving its value readable. Every rule here
    only adds ``[REDACTED]``, it never un-hides one.
    """
    redacted = _SK_PREFIXED_RE.sub("[REDACTED]", text)
    redacted = _STRIPE_KEY_RE.sub("[REDACTED]", redacted)
    redacted = _SK_KEY_RE.sub(_redact_sk_key_if_key_shaped, redacted)
    redacted = _JWT_RE.sub("[REDACTED]", redacted)
    redacted = _GITHUB_TOKEN_RE.sub("[REDACTED]", redacted)
    redacted = _JOB_TOKEN_RE.sub("[REDACTED]", redacted)
    return _URL_USERINFO_RE.sub(r"\1[REDACTED]\2", redacted)


def _decode_name_char(match: re.Match[str]) -> str:
    char = chr(int(match.group(1) or match.group(2), 16))
    return char if char in _DECODABLE_NAME_CHARS else match.group(0)


def _normalize_log_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = _ANSI_ESCAPE_RE.sub("", text)
    text = _FORMAT_CHARS_RE.sub("", text)
    return _ESCAPED_CHAR_RE.sub(_decode_name_char, text)


def _keyword_start(word: str) -> int | None:
    """Where the secret keyword ending the name ``word`` starts, or ``None`` if it has none."""
    if _SIGNATURE_KEYWORD_RE.fullmatch(word):
        return 0
    return next(
        (
            i
            for i in range(max(0, len(word) - _KEYWORD_MAX_CHARS), len(word))
            if _KEYWORD_FULL_RE.fullmatch(word, i)
        ),
        None,
    )


# A log repeats a few field names thousands of times, and deciding one costs a regex match per
# start position. A pure function of the name, so the answer can be kept. Only short names are:
# that bounds the memory, and keeps token-sized text out of a process-lifetime cache.
_MEMOIZED_NAME_MAX_CHARS: Final[int] = 40
_memoized_keyword_start = lru_cache(maxsize=4096)(_keyword_start)


def _redact_secret_values(text: str) -> str:
    """Replace the value of every ``<keyword><sep><value>`` pair with ``[REDACTED]``."""
    parts: list[str] = []
    copied = 0
    position = 0
    while (pair := _KV_NAME_RE.search(text, position)) is not None:
        position = pair.end(1)
        word = pair.group(1)
        keyword_start = (
            _memoized_keyword_start(word)
            if len(word) <= _MEMOIZED_NAME_MAX_CHARS
            else _keyword_start(word)
        )
        if keyword_start is None:
            # A keyword may still start inside this pair's value: rescan from there.
            continue
        # Matched only once a keyword is found: matching every candidate's value
        # (it runs to the next whitespace) made "a:a:a:..." quadratic.
        value = _KV_SEPARATOR_VALUE_RE.match(text, pair.end())
        if value is None:
            continue
        parts.append(text[copied : pair.start(1) + keyword_start])
        parts.append(f"{word[keyword_start:]}{value.group(1)}[REDACTED]")
        copied = position = value.end()
    parts.append(text[copied:])
    return "".join(parts)
