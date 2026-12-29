"""Parsers of Polymarket Gamma fields shared by discovery and venue resolution."""

import json
from datetime import datetime
from typing import Any, Mapping, Optional

from rivus.adapters.polymarket.market_data.errors import PolymarketMalformedMessageError


def _parse_polymarket_timestamp(ts_str: str) -> datetime:
    """Parse a Polymarket ISO timestamp; the caller decides what an absent one means."""
    try:
        return datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
    except (ValueError, TypeError, AttributeError) as exc:
        raise PolymarketMalformedMessageError("timestamp", ts_str) from exc


def _parse_clob_token_ids(raw: Mapping[str, Any]) -> Optional[tuple[str, str]]:
    """Extract (yes_token_id, no_token_id) from a raw Gamma API market dict.

    Tries clobTokenIds (JSON string or list) first, then falls back to the old
    tokens[] array format.

    Returns ``None`` — never a pair of empty strings — when there is no usable
    token pair: the field is absent, undecodable, too short, or a token dict is
    present but carries no ``token_id``, or both halves name the same token. A
    duplicated pair is unusable for the same reason an absent one is: nothing in
    it distinguishes yes from no, so a caller would be guessing which side it
    holds. Callers must treat ``None`` as absence and must never synthesize a
    pair from it.
    """
    clob_token_ids = raw.get("clobTokenIds")
    if clob_token_ids:
        if isinstance(clob_token_ids, str):
            try:
                clob_token_ids = json.loads(clob_token_ids)
            except json.JSONDecodeError:
                clob_token_ids = []
        if isinstance(clob_token_ids, list) and len(clob_token_ids) >= 2:
            yes_id, no_id = str(clob_token_ids[0]), str(clob_token_ids[1])
            if yes_id and no_id and yes_id != no_id:
                return yes_id, no_id

    tokens = raw.get("tokens", [])
    if len(tokens) >= 2:
        yes_tok = next((t for t in tokens if str(t.get("outcome", "")).lower() == "yes"), None)
        no_tok = next((t for t in tokens if str(t.get("outcome", "")).lower() == "no"), None)
        if yes_tok is None or no_tok is None:
            yes_tok, no_tok = tokens[0], tokens[1]
        yes_id, no_id = str(yes_tok.get("token_id", "")), str(no_tok.get("token_id", ""))
        if yes_id and no_id and yes_id != no_id:
            return yes_id, no_id

    return None
