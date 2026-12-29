"""A refused bar frequency is named; anything else typed into the field is still hidden."""

from __future__ import annotations

import pytest

from rivus.core.infra.config.rivus_config import RivusConfig


def _errors(frequency: str, **extra: object) -> str:
    config = {"strategy_name": "probe", "bar_frequencies": [frequency], **extra}
    with pytest.raises(Exception) as refused:
        RivusConfig.from_dict(config).validate()
    return str(refused.value)


@pytest.mark.parametrize("frequency", ["4h", "1w", "3m"])
def test_the_refused_frequency_is_named(frequency: str) -> None:
    assert f"bar frequency '{frequency}' is not valid" in _errors(frequency)


def test_a_reference_instruments_refused_frequency_is_named() -> None:
    reference = {"instrument_id": "okx_perp:BTC-USDT-SWAP", "frequencies": ["4h"]}

    said = _errors("1h", reference_instruments=[reference])

    assert "frequency '4h' is not valid" in said


def test_a_value_that_is_not_a_frequency_is_not_echoed() -> None:
    assert "hunter2pass" not in _errors("hunter2pass")
