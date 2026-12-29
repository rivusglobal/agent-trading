"""Whether this process may reach a vendor, as a typed capability.

The sandbox child never fetches live: the parent pre-materializes the cache and sets
``RIVUS_BAR_NO_BACKFILL=1``, so a child miss is a prewarm bug that fails loud. Fetch
paths call :meth:`Egress.require` before reaching a vendor or writing a fetch.
"""

from __future__ import annotations

from dataclasses import dataclass

from rivus.core.infra.process.env_hook import read_process_env

BAR_NO_BACKFILL_ENV = "RIVUS_BAR_NO_BACKFILL"
_BAR_NO_BACKFILL_ON = "1"


class EgressDeniedError(RuntimeError):
    """A fetch ran in a process that holds no egress."""


@dataclass(frozen=True)
class Egress:
    """``open``: this process may fetch from a vendor and write what it fetched."""

    open: bool

    def require(self, action: str) -> None:
        if not self.open:
            raise EgressDeniedError(
                f"{action} ran in the sandbox child ({BAR_NO_BACKFILL_ENV}=1); only the trusted "
                "parent fetches or writes"
            )


def process_egress() -> Egress:
    """This process's egress, read from its env (closed in the sandbox child)."""
    value = read_process_env(BAR_NO_BACKFILL_ENV)
    return Egress(open=value is None or value.strip() != _BAR_NO_BACKFILL_ON)


def live_fetch_disabled() -> bool:
    """True when this process holds no egress (the sandbox child)."""
    return not process_egress().open
