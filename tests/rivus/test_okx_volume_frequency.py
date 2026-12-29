"""An OKX derivative volume read on a frequency with no bar span is refused with a typed error."""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pytest
from numpy.testing import assert_allclose

from rivus.adapters.okx.volume_units import OkxVolumeUnitError, okx_base_unit_volumes
from rivus.core.market_data.bars.volume_units import VolumeReferenceColumns

_TS = [datetime(2026, 8, 1, tzinfo=timezone.utc)]
_REFERENCE = VolumeReferenceColumns()


@pytest.mark.parametrize("frequency", ["12h", "1W"])
def test_okx_perp_volume_on_a_frequency_without_a_bar_span_raises_the_typed_error(
    frequency: str,
) -> None:
    with pytest.raises(OkxVolumeUnitError):
        okx_base_unit_volumes(
            "okx_perp:BTC-USDT-SWAP",
            _TS,
            np.array([100.0]),
            frequency=frequency,
            reference=_REFERENCE,
        )


def test_a_non_okx_instrument_is_returned_unchanged_on_any_frequency() -> None:
    out = okx_base_unit_volumes(
        "binance:BTCUSDT", _TS, np.array([123.0]), frequency="12h", reference=_REFERENCE
    )
    assert_allclose(out, [123.0])
