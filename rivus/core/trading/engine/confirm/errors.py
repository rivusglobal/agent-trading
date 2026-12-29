"""Errors of ``rivus.core.trading.engine.confirm``."""


class ConfirmLaunchRefusedError(ValueError):
    """A confirm-mode engine cannot be started with this configuration."""
