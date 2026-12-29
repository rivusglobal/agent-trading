r"""Make tenant text safe to show a reviewer: nothing in it can rewrite the screen.

Every control, format, surrogate, private-use or unassigned character and line
separator (except ``\\n``/``\\t``) is shown as an escape, and surviving non-ASCII is
flagged with code points (homoglyphs). The approved hash is always of the RAW source.
"""

from __future__ import annotations

import io
import tokenize
import unicodedata
from dataclasses import dataclass
from typing import Final

_KEPT_CONTROLS: Final[frozenset[str]] = frozenset({"\n", "\t"})
_LINE_SEPARATOR_CATEGORIES: Final[frozenset[str]] = frozenset({"Zl", "Zp"})
_ASCII_LIMIT: Final[int] = 0x80
_BYTE_LIMIT: Final[int] = 0x100
_BMP_LIMIT: Final[int] = 0x10000
_HEAD_LINES: Final[int] = 3
#: Besides ``\\n``, the characters ``str.splitlines`` (and so possibly the interpreter) treats as
#: ending a line or as layout inside the first lines.
_AMBIGUOUS_HEAD_CHARS: Final[str] = "\r\x0b\x0c\x1c\x1d\x1e\x85\u2028\u2029"


@dataclass(frozen=True)
class DisplayText:
    """``text`` is safe to print; the counts are what a reviewer must see next to it."""

    text: str
    escaped_chars: int
    non_ascii_markers: tuple[str, ...]
    encoding_problem: str | None
    code_non_ascii_chars: int


def _escape(char: str) -> str:
    code = ord(char)
    if code < _BYTE_LIMIT:
        return f"\\x{code:02x}"
    if code < _BMP_LIMIT:
        return f"\\u{code:04x}"
    return f"\\U{code:08x}"


def _needs_escape(char: str) -> bool:
    if char in _KEPT_CONTROLS:
        return False
    category = unicodedata.category(char)
    return category.startswith("C") or category in _LINE_SEPARATOR_CATEGORIES


_LITERAL_TOKENS: Final[frozenset[int]] = frozenset(
    {tokenize.STRING, tokenize.COMMENT, tokenize.FSTRING_MIDDLE}
)


def code_non_ascii_chars(raw: str) -> int:
    """Non-ASCII characters outside string literals and comments.

    Blank-looking printable characters (U+3164, U+2800, NBSP...) can be invisible
    identifiers or tokens. If the source does not tokenize, every non-ASCII character
    counts (at least 1).
    """
    non_ascii_total = sum(1 for char in raw if ord(char) >= _ASCII_LIMIT)
    lines = io.StringIO(raw).readlines()
    starts = [0]
    for line in lines:
        starts.append(starts[-1] + len(line))
    literal = bytearray(len(raw))
    try:
        for token in tokenize.generate_tokens(io.StringIO(raw).readline):
            if token.type in _LITERAL_TOKENS:
                begin = starts[token.start[0] - 1] + token.start[1]
                end = starts[token.end[0] - 1] + token.end[1]
                literal[begin:end] = b"\x01" * (end - begin)
    except (tokenize.TokenError, SyntaxError, UnicodeEncodeError):
        return non_ascii_total
    return sum(
        1 for index, char in enumerate(raw) if ord(char) >= _ASCII_LIMIT and not literal[index]
    )


def source_encoding_problem(code: str) -> str | None:
    r"""Why the interpreter MAY decode this source differently from what a reviewer read.

    Simplest sound rule (modelling the interpreter exactly produced bypasses): flag a
    BOM, ``coding`` (any case) in the first three lines under every ``str.splitlines``
    separator, or a lone ``\\r``/form feed there. Over-refusal is the safe side; ``None``
    means none of these.
    """
    if any(0xD800 <= ord(char) <= 0xDFFF for char in code):
        return "characters UTF-8 cannot encode (the file could not be written as UTF-8)"
    if code.startswith("\ufeff"):
        return "UTF-8 BOM"
    head_lines = code.splitlines(keepends=True)[:_HEAD_LINES]
    head = "".join(head_lines)
    if any(char in head for char in _AMBIGUOUS_HEAD_CHARS):
        return "a form feed or non-\\n line separator in the first lines"
    if "coding" in head.lower():
        return "a 'coding' declaration in the first lines (PEP 263 cookie)"
    return None


def escape_for_display(raw: str) -> DisplayText:
    """The text with every control/format/separator character made visible, plus the markers."""
    out: list[str] = []
    escaped = 0
    markers: list[str] = []
    for number, line in enumerate(raw.split("\n"), start=1):
        visible = []
        for char in line:
            if _needs_escape(char):
                visible.append(_escape(char))
                escaped += 1
            else:
                visible.append(char)
        out.append("".join(visible))
        non_ascii = [c for c in line if ord(c) >= _ASCII_LIMIT and not _needs_escape(c)]
        if non_ascii:
            names = ", ".join(
                f"U+{ord(c):04X} {unicodedata.name(c, 'UNNAMED')}" for c in dict.fromkeys(non_ascii)
            )
            markers.append(f"!! line {number} has non-ASCII text: {names}")
    return DisplayText(
        "\n".join(out),
        escaped,
        tuple(markers),
        source_encoding_problem(raw),
        code_non_ascii_chars(raw),
    )


def safe_line(text: str) -> str:
    """One tenant-controlled string (an id, a class name, a failure reason) made safe to log."""
    return escape_for_display(text).text.replace("\n", "\\n")
