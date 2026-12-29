"""What the ingest needs from a vendor layer: one DataFrame per (dataset, key, window)."""

from __future__ import annotations

from typing import Protocol

import pandas as pd


class VendorFetcher(Protocol):
    def fetch(self, dataset: str, key: str, start: str, end: str) -> pd.DataFrame: ...
