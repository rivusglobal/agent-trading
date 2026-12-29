"""Small value types and enums of ``rivus.adapters.coinbase``."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional


@dataclass(frozen=True)
class CoinbaseRequest:
    method: str
    url: str
    path: str
    params: Optional[Dict[str, str]]
    body_str: str
