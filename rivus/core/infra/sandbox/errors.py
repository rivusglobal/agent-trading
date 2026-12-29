"""Errors of ``rivus.core.infra.sandbox``."""


class ConfinementUnavailableError(RuntimeError):
    """A confinement step is unsupported or refused here; the process is NOT confined."""

    def __init__(self, step: str, errno_value: int) -> None:
        super().__init__(f"{step} failed: errno {errno_value}")
        self.step = step
        self.errno_value = errno_value
