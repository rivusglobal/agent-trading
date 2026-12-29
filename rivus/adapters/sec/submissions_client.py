"""SecSubmissionsClient protocol: SEC EDGAR's submissions endpoint (``filers``,
``fetch_submissions``, ``fetch_submissions_page``).

Kept separate from the ``@runtime_checkable`` ``SecXbrlClient`` protocol so its
other implementers need not know submissions; ``HttpSecXbrlClient`` satisfies both.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from rivus.adapters.sec.symbol_ledger import FilerWindow
from rivus.adapters.sec.types import SecFilingArrays, SecSubmissions


@runtime_checkable
class SecSubmissionsClient(Protocol):
    """Resolves a ticker to a CIK and fetches raw SEC submissions JSON."""

    def filers(self, symbol: str) -> tuple[FilerWindow, ...]:
        """Every holder of ``symbol``, oldest first; raises ``KeyError`` if there was never one."""
        ...

    def fetch_submissions(self, cik: int) -> SecSubmissions:
        """Return the main submissions document for ``cik``.

        Carries the most recent ~1000 filings under ``filings.recent`` and the
        overflow-page index under ``filings.files``.
        """
        ...

    def fetch_submissions_page(self, document_name: str) -> SecFilingArrays:
        """Return one overflow page named by a ``filings.files[].name`` entry."""
        ...
