"""Without a venue connection extension: connect directly, and drop no stored setting."""

from __future__ import annotations

import subprocess
import sys

import pytest
import requests

from rivus.core.trading.live.venue_connection import through


def test_with_no_custom_connection_the_session_is_direct_and_ignores_the_environment() -> None:
    with requests.Session() as session:
        assert through(None, session) is session
        assert session.proxies == {}
        assert session.trust_env is False


@pytest.mark.parametrize(
    ("declared", "refusal"),
    [("", "has no attribute 'EXTENSION'"), ("named.EXTENSION = None\n", "has no EXTENSION")],
)
def test_an_unusable_private_extension_module_stops_the_process(
    declared: str, refusal: str
) -> None:
    script = (
        "import importlib.machinery, sys, types\n"
        "name = 'rivus.core.trading.live.private_venue_connection'\n"
        "named = types.ModuleType(name)\n"
        "named.__spec__ = importlib.machinery.ModuleSpec(name, None)\n"
        f"{declared}"
        "sys.modules[name] = named\n"
        "import rivus.core.infra.config.rivus_config\n"
    )

    started = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)

    assert started.returncode != 0
    assert refusal in started.stderr


def test_a_setting_handed_straight_to_the_config_is_refused_not_dropped() -> None:
    script = (
        "import sys\n"
        "sys.modules['rivus.core.trading.live.private_venue_connection'] = None\n"
        "from rivus.core.infra.config.rivus_config import RivusConfig\n"
        "try:\n"
        "    RivusConfig(extension_settings={'some_extension_setting': 'x'})\n"
        "except ValueError as exc:\n"
        "    print(exc)\n"
    )

    refusal = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=True
    ).stdout

    assert "venue connection extension" in refusal and "not installed" in refusal


def test_a_setting_nothing_owns_is_refused_and_the_missing_extension_named() -> None:
    script = (
        "import sys\n"
        "sys.modules['rivus.core.trading.live.private_venue_connection'] = None\n"
        "from rivus.core.infra.config.rivus_config import RivusConfig\n"
        "try:\n"
        "    RivusConfig.from_dict({'mode': 'live', 'some_extension_setting': 'x'})\n"
        "except ValueError as exc:\n"
        "    print(exc)\n"
    )

    refusal = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=True
    ).stdout

    assert "Unknown config key" in refusal
    assert "venue connection extension" in refusal and "not installed" in refusal
