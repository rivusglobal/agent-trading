"""The ONE recording configuration a paper/live engine runs with."""

from rivus.core.trading.recording.constant import DEFAULT_FLUSH_ROWS, REALTIME_RETENTION_ROWS
from rivus.core.trading.recording.types import RecordingConfig, RecordingMode


def realtime_recording_config() -> RecordingConfig:
    """Return the bounded-retention recording config for paper and live.

    * ``IN_MEMORY`` holds every row and is drained only by ``_finalize``, which a realtime engine
      never calls, so it grows without bound.
    * ``SPILL`` needs a per-run directory under per-job scratch. A realtime process has no job
      scratch, and ``get_storage_backend()`` raises when ``S3_BUCKET`` is unset, the normal paper
      configuration.

    The one place that answers the question for both paper and live.
    """
    return RecordingConfig(
        mode=RecordingMode.BOUNDED_MEMORY,
        root=None,
        flush_rows=DEFAULT_FLUSH_ROWS,
        max_rows=REALTIME_RETENTION_ROWS,
    )
