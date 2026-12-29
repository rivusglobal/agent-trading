"""Errors of ``rivus.adapters.polymarket.discovery``."""


class FeeScheduleSampleMismatchError(Exception):
    """Gamma's captured taker rate differs from the rate a live fill actually paid."""
