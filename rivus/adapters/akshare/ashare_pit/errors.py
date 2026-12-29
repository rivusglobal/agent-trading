"""Errors of ``rivus.adapters.akshare.ashare_pit``."""

from __future__ import annotations


class VendorTimeoutError(TimeoutError):
    def __init__(self, seconds: float) -> None:
        super().__init__(f"vendor call exceeded {seconds:g}s and was abandoned")
        self.seconds = seconds
