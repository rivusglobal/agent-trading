"""Test-process guard: no outbound network, no real credentials, no developer dotenv files.

``install()`` runs from the Private root ``conftest.py`` at import, so the controller and every
xdist worker install it before any test module is collected. Product runs load that conftest
through ``scripts/product_tests_overlay.py``; a product run without the overlay loads this file
from the product root ``conftest.py``. Three parts:

- Any ``socket.connect`` / ``connect_ex`` to an address that is not loopback (IPv4, IPv6) or a
  unix socket raises ``RealNetworkAttemptError`` naming the address and the running test. Every
  attempt is also recorded, and the test fails after its call phase even when the code under
  test swallowed the error. C-level clients (libpq) do not go through Python sockets; their
  endpoints are the loopback-only variables below.
- A credential variable with a value is removed from ``os.environ`` before any worker starts: a
  name ending in ``CREDENTIAL_SUFFIXES``, starting with ``CREDENTIAL_PREFIXES``, listed in
  ``CREDENTIAL_NAMES`` or named by the provider tables in ``rivus.agents.runtime.providers.auth``.
  The run header names what was removed, never a value. The pinned test AWS credentials
  (``TEST_AWS_CREDENTIALS``) stay.
- Endpoint and credential-store pointers (``SCRUBBED_PREFIXES``, ``SCRUBBED_NAMES``) are removed
  from ``os.environ``. Database endpoints (``LOOPBACK_ONLY_NAMES`` and every ``*_DSN``) are kept
  when they point at loopback and stop the session otherwise, as does a deployed ``RIVUS_ENV``.
- ``load_env`` never reads the developer's dotenv files (any other path still loads, so tests of
  the loader itself keep working).

``RIVUS_TEST_ALLOW_REAL_AWS=1``, the gate that un-skips ``requires_real_aws`` tests, lifts all
three. Nothing else does.
"""

from __future__ import annotations

import importlib
import importlib.util
import ipaddress
import os
import re
import socket
from collections.abc import Callable, Generator, Mapping
from pathlib import Path
from typing import Final
from urllib.parse import urlsplit

import pytest

import rivus.adapters.local.process.env as _process_env
from rivus.core.infra.process.deployed_env import OUTBOUND_DELIVERY_ENVS

ALLOW_REAL_NETWORK_ENV: Final[str] = "RIVUS_TEST_ALLOW_REAL_AWS"

CREDENTIAL_SUFFIXES: Final[tuple[str, ...]] = (
    "_KEY",
    "_TOKEN",
    "_PAT",
    "_SECRET",
    "_PASSWORD",
    "_PASSPHRASE",
    "_KEY_PATH",
    "_ACCESS_KEY_ID",
    "_CONNECTION_STRING",
)
CREDENTIAL_PREFIXES: Final[tuple[str, ...]] = (
    "RIVUS_SMTP_",
    "SMTP_",
    "POLY_",
    "POLYMARKET_",
    "ROBINHOOD_",
    "KALSHI_",
    "OKX_",
    "COINBASE_",
    "ALPACA_",
    "BINANCE_",
    "BYBIT_",
    "STRIPE_",
)
CREDENTIAL_NAMES: Final[frozenset[str]] = frozenset(
    {"API_KEY", "PRIVATE_KEY", "REDDIT_CLIENT_ID", "GOOGLE_APPLICATION_CREDENTIALS"}
)
TEST_AWS_CREDENTIALS: Final[dict[str, str]] = {
    "AWS_ACCESS_KEY_ID": "rivus-test-access-key",
    "AWS_SECRET_ACCESS_KEY": "rivus-test-secret-key",
    "AWS_SESSION_TOKEN": "rivus-test-session-token",
}

SCRUBBED_PREFIXES: Final[tuple[str, ...]] = ("AZURE_", "RIVUS_AZURE_BATCH_", "AWS_CONTAINER_")
SCRUBBED_SUFFIXES: Final[tuple[str, ...]] = ("_KEY_VAULT_URL",)
SCRUBBED_NAMES: Final[frozenset[str]] = frozenset(
    {
        "AWS_PROFILE",
        "AWS_DEFAULT_PROFILE",
        "AWS_SHARED_CREDENTIALS_FILE",
        "AWS_SECRETS_ENABLED",
        "AWS_SECRETS_ENV",
        "GCP_SECRETS_ENABLED",
        "RIVUS_SECRET_PROVIDER",
        "RIVUS_SECRETS_ENV",
        "RIVUS_BLOB_ACCOUNT_URL",
        "RIVUS_BLOB_CONTAINER",
        "RIVUS_INTERNAL_API_URL",
        "RIVUS_API_BASE_URL",
        "COMPUTE_WORKER_URL",
        "TRADING_WORKER_URL",
        "AGENT_WORKER_URL",
        "ENGINE_WORKER_URL",
        "PGSERVICE",
        "PGSERVICEFILE",
        "PGPASSFILE",
    }
)
LOOPBACK_ONLY_NAMES: Final[frozenset[str]] = frozenset(
    {"PGHOST", "PGHOSTADDR", "RIVUS_POSTGRES_INTERNAL_HOST", "DATABASE_URL"}
)

_KEYWORD_HOST = re.compile(r"(?:^|\s)host(?:addr)?\s*=\s*'?([^'\s]+)")
_blocked: list[str] = []
_removed_credentials: list[str] = []


class RealNetworkAttemptError(RuntimeError):
    """A test opened a socket to a non-loopback address, or the session env points off-host."""


def real_network_allowed() -> bool:
    """True when the run opted into real network (and real AWS) with the documented gate."""
    return bool((os.environ.get(ALLOW_REAL_NETWORK_ENV) or "").strip())


requires_real_aws: Final = pytest.mark.skipif(
    not real_network_allowed(),
    reason=f"needs real AWS; set {ALLOW_REAL_NETWORK_ENV}=1 to opt in",
)


def _host_is_local(host: str) -> bool:
    if not host or host.startswith("/") or host in ("localhost", "localhost.localdomain"):
        return True
    if host.endswith(".localhost"):
        return True
    infos = socket.getaddrinfo(host.strip("[]").split("%")[0], None)
    for info in infos:
        ip = ipaddress.ip_address(str(info[4][0]).split("%")[0])
        if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
            ip = ip.ipv4_mapped
        if not ip.is_loopback:
            return False
    return True


def _address_is_local(address: object) -> bool:
    if isinstance(address, (str, bytes)):
        return True
    host = address[0] if isinstance(address, tuple) and address else ""
    return _host_is_local(host.decode() if isinstance(host, bytes) else str(host))


def refuse_off_host(address: object) -> None:
    """Raise for a connect address that is not loopback or a unix socket, and record it."""
    if _address_is_local(address):
        return
    test = os.environ.get("PYTEST_CURRENT_TEST", "<no running test>")
    message = f"blocked outbound connect to {address!r} from {test}"
    _blocked.append(message)
    raise RealNetworkAttemptError(message)


_Address = tuple[object, ...] | str | bytes
_real_connect = socket.socket.connect
_real_connect_ex = socket.socket.connect_ex


def _guarded_connect(self: socket.socket, address: _Address) -> None:
    refuse_off_host(address)
    _real_connect(self, address)


def _guarded_connect_ex(self: socket.socket, address: _Address) -> int:
    refuse_off_host(address)
    return _real_connect_ex(self, address)


def _dsn_hosts(value: str) -> list[str]:
    if "://" in value:
        return [urlsplit(value).hostname or ""]
    return [h for match in _KEYWORD_HOST.findall(value) for h in match.split(",")]


def credential_names(environ: Mapping[str, str]) -> list[str]:
    """Names in ``environ`` that carry a credential value, sorted. Never the values."""
    provider: set[str] = set()
    # The provider tables exist only where the agent packages do.
    if importlib.util.find_spec("rivus.agents") is not None:
        auth = importlib.import_module("rivus.agents.runtime.providers.auth")
        provider = set(auth.PROVIDER_ENV_MAP.values()) | set(auth.SECRET_REF_ENV_NAMES)
    return sorted(
        name
        for name, value in environ.items()
        if value.strip()
        and TEST_AWS_CREDENTIALS.get(name) != value
        and (
            name in CREDENTIAL_NAMES
            or name in provider
            or name.endswith(CREDENTIAL_SUFFIXES)
            or name.startswith(CREDENTIAL_PREFIXES)
        )
    )


def check_environment() -> None:
    """Refuse a deployed env or an off-host database; remove credentials and endpoint pointers."""
    if os.environ.get("RIVUS_ENV", "").strip().lower() in OUTBOUND_DELIVERY_ENVS:
        raise pytest.UsageError(
            f"RIVUS_ENV={os.environ['RIVUS_ENV']!r} is a deployed environment; tests refuse it"
        )
    for name in credential_names(os.environ):
        del os.environ[name]
        _removed_credentials.append(name)
    for name in list(os.environ):
        if name in LOOPBACK_ONLY_NAMES or name.endswith("_DSN"):
            value = os.environ[name]
            hosts = _dsn_hosts(value) if name.endswith(("_DSN", "_URL")) else value.split(",")
            off_host = [h for h in hosts if not _host_is_local(h)]
            if off_host:
                raise pytest.UsageError(
                    f"{name} points at {off_host}; tests only use a loopback Postgres "
                    f"(tests/support/throwaway_postgres.py). Unset it for the run."
                )
        elif (
            name in SCRUBBED_NAMES
            or name.endswith(SCRUBBED_SUFFIXES)
            or name.startswith(SCRUBBED_PREFIXES)
        ):
            del os.environ[name]


def _without_developer_dotenv(developer: frozenset[Path]) -> Callable[..., list[Path]]:
    real = _process_env.dotenv_paths

    def dotenv_paths(*, cwd: Path | None = None, home: Path | None = None) -> list[Path]:
        return [p for p in real(cwd=cwd, home=home) if p.resolve() not in developer]

    return dotenv_paths


def install() -> None:
    """Install all three parts once per process; a no-op under the real-network gate."""
    if real_network_allowed() or socket.socket.connect is _guarded_connect:
        return
    check_environment()
    developer = frozenset(p.resolve() for p in _process_env.dotenv_paths())
    patch = pytest.MonkeyPatch()
    patch.setattr(_process_env, "dotenv_paths", _without_developer_dotenv(developer))
    patch.setattr(socket.socket, "connect", _guarded_connect)
    patch.setattr(socket.socket, "connect_ex", _guarded_connect_ex)


def pytest_report_header() -> str | None:
    """One header line naming the credential variables this process removed (never a value)."""
    if not _removed_credentials:
        return None
    return "credential variables removed from the test environment: " + ", ".join(
        _removed_credentials
    )


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item: pytest.Item) -> Generator[None, object, object]:
    """Fail a test whose code reached the network even if it swallowed the error."""
    _blocked.clear()
    result = yield
    if _blocked:
        raise RealNetworkAttemptError(f"{item.nodeid}: {_blocked[0]} ({len(_blocked)} attempts)")
    return result
