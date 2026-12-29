"""Root pytest configuration for standalone agent-trading."""

from __future__ import annotations

import importlib
import importlib.util
import os
import sys
import tempfile
from pathlib import Path

import pytest

# Ensure repository root is importable regardless of pytest invocation mode.
sys.path.insert(0, str(Path(__file__).resolve().parent))

# On macOS/Apple Silicon, torch and lightgbm each ship a libomp.dylib.
# Importing lightgbm first prevents OpenMP initialization crashes when both are loaded.
if importlib.util.find_spec("lightgbm") is not None:
    importlib.import_module("lightgbm")

from tests.support import network_guard

# Before any test module: no outbound connections, no real credentials, no dotenv files.
network_guard.install()
if not network_guard.real_network_allowed():
    os.environ.update(network_guard.TEST_AWS_CREDENTIALS)
    os.environ["RIVUS_DATA_ROOT"] = tempfile.mkdtemp(prefix="agent_trading_tests_")

# Dummy cloud settings so unit tests never read an ambient AWS profile.
os.environ.setdefault("AWS_EC2_METADATA_DISABLED", "true")
os.environ.setdefault("AWS_DEFAULT_REGION", "us-east-1")
os.environ.setdefault("AWS_REGION", "us-east-1")
os.environ.setdefault("AWS_CONFIG_FILE", os.devnull)
os.environ.pop("AWS_PROFILE", None)
os.environ.pop("AWS_DEFAULT_PROFILE", None)


def pytest_configure(config: pytest.Config) -> None:
    """Install local package runtime hooks before test collection."""
    if not config.pluginmanager.has_plugin("rivus_network_guard"):
        config.pluginmanager.register(network_guard, "rivus_network_guard")
    from rivus.adapters.local.bootstrap import compose_local

    compose_local()
