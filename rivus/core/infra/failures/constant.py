"""Constants of ``rivus.core.infra.failures``."""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Final

# Longest redacted exception summary a FailureRecord carries (the redaction keeps the tail).
FAILURE_SUMMARY_MAX_CHARS: Final[int] = 4000

# ``log_emitter`` fields for a site that logs the event and the exception only.
NO_LOG_FIELDS: Final[Mapping[str, object]] = MappingProxyType({})
