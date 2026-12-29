"""Shared pytest settings for agent-trading unit tests."""

from __future__ import annotations

from hypothesis import settings

settings.register_profile(
    "agent_trading",
    max_examples=40,
    deadline=None,
    derandomize=True,
    database=None,
)
settings.load_profile("agent_trading")

# Avoid all-core thread pool overhead on tiny synthetic unit-test matrices.
try:
    from rivus.core.research.ml.models.constant import DEFAULT_XGB_PARAMS

    DEFAULT_XGB_PARAMS.setdefault("nthread", 1)
except ImportError:
    pass

try:
    from rivus.core.research.ml.models.lgb_model import DEFAULT_LGB_PARAMS

    DEFAULT_LGB_PARAMS.setdefault("num_threads", 1)
except ImportError:
    pass
