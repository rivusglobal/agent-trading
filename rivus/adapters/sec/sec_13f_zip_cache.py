"""Per-run cache of 13F bulk ZIPs: each window token is fetched once per run, not per entry."""

from __future__ import annotations

import threading
from collections.abc import Callable


class Sec13fZipCache:
    """Wraps a ZIP fetcher; a window's bytes or its failure is stored and replayed.

    One instance lives in the run's ``SharedClientPool``, so every entry of the run shares it.
    A failed window re-raises the SAME error for later entries instead of re-hitting SEC.
    The fetch is under a lock, so entries running at once still download a window once.
    """

    def __init__(self, fetch_zip: Callable[[str], bytes]) -> None:
        self._fetch_zip = fetch_zip
        self._results: dict[str, bytes | Exception] = {}
        self._lock = threading.Lock()

    def __call__(self, window: str) -> bytes:
        with self._lock:
            if window not in self._results:
                try:
                    self._results[window] = self._fetch_zip(window)
                except ConnectionError as exc:  # fetch boundary: remember the failure per window
                    self._results[window] = exc
            result = self._results[window]
        if isinstance(result, Exception):
            raise result
        return result
