"""What a subscription handshake says about one requested stream."""

from __future__ import annotations

from enum import StrEnum


class StreamStatus(StrEnum):
    OK = "ok"
    NOT_PRODUCED = "not_produced"
    TOO_OLD = "too_old"
