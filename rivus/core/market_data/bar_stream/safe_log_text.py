"""A log-safe form of an untrusted field, in a module light enough for any log path to import."""

from __future__ import annotations

from rivus.core.infra.log.redaction import mask_secret_values
from rivus.core.market_data.bar_stream.shared.bar_producer_constant import MAX_LOG_FIELD_CHARS


def safe_log_text(value: object, max_chars: int = MAX_LOG_FIELD_CHARS) -> str:
    r"""A log-safe form of an untrusted field: escaped and length-capped.

    ``"`` becomes ``\\x22`` so a line cannot forge a ``"key": value`` pair alert queries
    match. Longer values end ``...(N chars)``. Not injective (same prefix and length
    render alike), accepted: it can only merge counts in the per-instrument
    ``nats_bar_log_shard_claim_refused`` alert, never suppress a page.
    """
    if type(value) is str:
        # Registered secrets (rivus.core's one registry) are masked in RAW form, before the cap
        # and before ascii(): the log filters match verbatim, and after escaping a PEM, a value
        # with a quote or backslash, or a non-ASCII value no longer matches. Masking first also
        # means a secret straddling the cap is never half-shown. The escaped forms need no
        # separate registration: no secret survives into the text that is escaped. The mask
        # marker is plain ASCII, so ascii() leaves it unchanged; no-op when none is registered.
        value = mask_secret_values(value)
        escaped = ascii(value[:max_chars]).replace('"', "\\x22")
        if len(value) > max_chars:
            return f"{escaped}...({len(value)} chars)"
        return escaped
    return f"<{type(value).__name__}>"
