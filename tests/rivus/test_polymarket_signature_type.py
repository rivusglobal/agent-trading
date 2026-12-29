"""The wallet type reaches the CLOB client; unset keeps PROXY, an unknown value refuses."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from polymarket.models.clob import ApiKeyCreds

from rivus.adapters.polymarket.trading import client as clob
from rivus.adapters.polymarket.trading import signing
from rivus.core.trading.brokers.types import FunderSignatureType


class _FakeClobClient(clob.PolymarketClobClient):
    def __init__(self, **kwargs: str | int) -> None:
        self.kwargs = kwargs

    def create_or_derive_api_key(self) -> ApiKeyCreds:
        return signing.api_creds("k", "s", "p")

    def set_api_creds(self, creds: ApiKeyCreds) -> None:
        return None


@pytest.fixture(autouse=True)
def _wallet_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("POLY_PRIVATE_KEY", "0x" + "1" * 64)
    monkeypatch.setenv("POLY_FUNDER_ADDRESS", "0x" + "2" * 40)
    monkeypatch.delenv("POLY_SIGNATURE_TYPE", raising=False)


def test_an_unset_wallet_type_signs_as_proxy() -> None:
    assert clob.build_clob_client(_FakeClobClient).kwargs["signature_type"] == 1


@pytest.mark.parametrize("chosen", list(FunderSignatureType))
def test_the_chosen_wallet_type_is_what_the_client_signs_with(
    chosen: FunderSignatureType, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("POLY_SIGNATURE_TYPE", str(chosen.value))
    assert clob.build_clob_client(_FakeClobClient).kwargs["signature_type"] == chosen.value


@pytest.mark.parametrize("bad", ["0", "4", "safe"])
def test_an_unknown_wallet_type_refuses_before_a_client_exists(
    bad: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("POLY_SIGNATURE_TYPE", bad)
    with pytest.raises(ValueError):
        clob.build_clob_client(_FakeClobClient)


def test_build_clob_client_does_not_load_dotenv_into_process_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_home = tmp_path / "home"
    fake_cwd = tmp_path / "cwd"
    fake_home.mkdir()
    fake_cwd.mkdir()
    (fake_home / ".env").write_text(
        "UNRELATED_HOME_DOTENV_KEY=from_home\nPOLY_PRIVATE_KEY=0x" + "9" * 64 + "\n",
        encoding="utf-8",
    )
    (fake_cwd / ".env").write_text(
        "UNRELATED_CWD_DOTENV_KEY=from_cwd\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.chdir(fake_cwd)
    monkeypatch.delenv("UNRELATED_HOME_DOTENV_KEY", raising=False)
    monkeypatch.delenv("UNRELATED_CWD_DOTENV_KEY", raising=False)

    built = clob.build_clob_client(_FakeClobClient)

    assert built.kwargs["key"] == "0x" + "1" * 64
    assert "UNRELATED_HOME_DOTENV_KEY" not in os.environ
    assert "UNRELATED_CWD_DOTENV_KEY" not in os.environ

    monkeypatch.delenv("POLY_PRIVATE_KEY", raising=False)
    with pytest.raises(KeyError):
        clob.build_clob_client(_FakeClobClient)
    assert "UNRELATED_HOME_DOTENV_KEY" not in os.environ
