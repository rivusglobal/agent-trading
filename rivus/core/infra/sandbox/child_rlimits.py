"""OS resource limits for the submission-validator harness children.

The child applies them itself as the first statements of its source, before any
import of ours or submitted code, never via ``preexec_fn``: running Python between
fork and exec in a threaded parent intermittently crashed children and hid the real
error.
"""

import os
import sys
from typing import Final

# Cap CPU seconds and open files so a compute-bound runaway or fd exhaustion is
# killed by the kernel (SIGXCPU) rather than only by the caller's wall-clock
# timeout — a hard bar measured off the child's OWN consumed CPU, so it does not
# widen with a contention-tolerant wall-clock budget. RLIMIT_AS is deliberately NOT set in the
# prelude: on macOS it kills the interpreter during numpy import, so CPU-time plus the wall-clock
# timeout is the portable bar. The pre-warmed strategy child sets it on Linux only, via
# apply_child_rlimits.
RLIMIT_CPU_SECONDS: Final[int] = 15
RLIMIT_OPEN_FILES: Final[int] = 256
# Address-space cap for the pre-warmed strategy validator child (Linux only: on macOS RLIMIT_AS
# is not enforced for the heap and kills the interpreter during numpy import, so there the wall
# clock and CPU limit are the only memory-hog bound). Sized above an imported framework graph.
RLIMIT_ADDRESS_SPACE_BYTES: Final[int] = 8 * 1024**3

# Env the three validator children inherit: only what is needed to import rivus and
# run pure-Python code, never credentials. (Defense-in-depth: callers already scrub their env,
# but this isolation must not depend on that upstream invariant.) Single owner; the validators
# import it. (The bounded_* sandbox allowlists are different knowledge: each is a deliberate
# per-sandbox credential boundary and stays separate.)
VALIDATOR_CHILD_ENV_PASSTHROUGH: Final[tuple[str, ...]] = (
    "PATH",
    "PYTHONPATH",
    "RIVUS_DATA_ROOT",
    "HOME",
    "VIRTUAL_ENV",
)

CHILD_RLIMIT_PRELUDE: Final[str] = f"""
import os as _rlimit_os
if _rlimit_os.name == "posix":
    import resource as _rlimit_resource
    _rlimit_resource.setrlimit(
        _rlimit_resource.RLIMIT_CPU, ({RLIMIT_CPU_SECONDS}, {RLIMIT_CPU_SECONDS})
    )
    _rlimit_resource.setrlimit(
        _rlimit_resource.RLIMIT_NOFILE, ({RLIMIT_OPEN_FILES}, {RLIMIT_OPEN_FILES})
    )
"""


def apply_child_rlimits() -> None:
    """Apply the :data:`CHILD_RLIMIT_PRELUDE` limits to the calling process.

    Must run before any submitted code does.
    """
    if os.name == "posix":
        import resource

        resource.setrlimit(resource.RLIMIT_CPU, (RLIMIT_CPU_SECONDS, RLIMIT_CPU_SECONDS))
        resource.setrlimit(resource.RLIMIT_NOFILE, (RLIMIT_OPEN_FILES, RLIMIT_OPEN_FILES))
        if sys.platform == "linux":
            resource.setrlimit(
                resource.RLIMIT_AS, (RLIMIT_ADDRESS_SPACE_BYTES, RLIMIT_ADDRESS_SPACE_BYTES)
            )
