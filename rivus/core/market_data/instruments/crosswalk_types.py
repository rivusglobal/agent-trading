"""CUSIP-to-ticker mapping client protocol and the unresolved-CUSIP error."""

from __future__ import annotations

from typing import Protocol


class CusipMappingClientProtocol(Protocol):
    """The subset of the vendor reference client the enrichment step needs."""

    def map_cusips(self, cusips: list[str]) -> dict[str, str]: ...


class UnresolvedCusipsError(RuntimeError):
    """CUSIPs remained unresolved after consulting the crosswalk and the vendor.

    Carries the offending CUSIPs so the operator knows exactly which to
    hand-verify. Never a silent drop — an unresolved constituent must not be
    omitted from a basket.
    """

    def __init__(self, cusips: set[str]) -> None:
        self.cusips = cusips
        joined = ", ".join(sorted(cusips))
        super().__init__(
            f"{len(cusips)} CUSIP(s) unresolved after the crosswalk + Polygon reference: "
            f"{joined}. Add a hand-verified crosswalk row before including these "
            "constituents — never silently dropped."
        )
