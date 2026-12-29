"""REST ``Bar`` objects to engine ``Bar`` objects."""

from __future__ import annotations

import math
from typing import Dict

from rivus.core.market_data.bars.bar_builder import Bar as EngineBar
from rivus.core.market_data.bars.bar_builder import (
    Frequency,
    float_or_nan,
    resolve_bar_vwap,
)
from rivus.core.market_data.client import Bar as RestBar


def convert_rest_bar_to_engine_bar(
    rest_bar: RestBar,
    frequency: Frequency,
) -> EngineBar:
    """Convert one REST API ``Bar`` to a sealed engine ``Bar``."""
    quote_volume = float_or_nan(rest_bar.quote_volume)
    base_volume = float_or_nan(rest_bar.base_volume)
    return EngineBar(
        instrument_id=rest_bar.instrument_id,
        timestamp=rest_bar.timestamp,
        frequency=frequency,
        open=float(rest_bar.open),
        high=float(rest_bar.high),
        low=float(rest_bar.low),
        close=float(rest_bar.close),
        volume=float(rest_bar.volume),
        vwap=resolve_bar_vwap(rest_bar.vwap, quote_volume, base_volume),
        is_sealed=True,
        quote_volume=quote_volume,
        base_volume=base_volume,
        buy_volume=float_or_nan(rest_bar.buy_volume),
        sell_volume=float_or_nan(rest_bar.sell_volume),
        split_factor=float_or_nan(rest_bar.split_factor),
        price_scale_factor=float_or_nan(rest_bar.price_scale_factor),
    )


def convert_rest_bars_to_engine_bars(
    bars: Dict[str, Dict[str, list]],
) -> Dict[str, Dict[str, list]]:
    """Convert REST API Bar objects to engine Bar objects."""

    freq_map = {f.value: f for f in Frequency}
    # Normalize prediction-market legacy 60-second bars to the canonical 1m enum.
    freq_map["60s"] = Frequency.M_1
    engine_bars: Dict[str, Dict[str, list]] = {}
    nan = float("nan")
    isfinite = math.isfinite
    isnan = math.isnan
    engine_bar = EngineBar
    for inst_id, freq_dict in bars.items():
        inst_map: Dict[str, list] = {}
        engine_bars[inst_id] = inst_map
        for freq_str, bar_list in freq_dict.items():
            freq_enum = freq_map.get(freq_str)
            if freq_enum is None:
                raise ValueError(
                    f"Cannot convert REST bars with unsupported frequency {freq_str!r}; "
                    "dropping an accepted data series would make the backtest incomplete"
                )
            converted: list[EngineBar] = []
            append = converted.append
            for b in bar_list:
                qv_raw = b.quote_volume
                qv = nan if qv_raw is None else float(qv_raw)
                bv_raw = b.base_volume
                bv = nan if bv_raw is None else float(bv_raw)
                vw_raw = b.vwap
                if vw_raw is not None:
                    vw = float(vw_raw)
                    if not (isfinite(vw) and vw > 0.0):
                        vw = nan if (isnan(qv) or isnan(bv) or bv == 0.0) else qv / bv
                else:
                    vw = nan if (isnan(qv) or isnan(bv) or bv == 0.0) else qv / bv
                buy_raw = b.buy_volume
                sell_raw = b.sell_volume
                sf_raw = b.split_factor
                psf_raw = b.price_scale_factor
                append(
                    engine_bar(
                        b.instrument_id,
                        b.timestamp,
                        freq_enum,
                        float(b.open),
                        float(b.high),
                        float(b.low),
                        float(b.close),
                        float(b.volume),
                        0,
                        vw,
                        True,
                        qv,
                        bv,
                        nan if buy_raw is None else float(buy_raw),
                        nan if sell_raw is None else float(sell_raw),
                        nan if sf_raw is None else float(sf_raw),
                        nan if psf_raw is None else float(psf_raw),
                    )
                )
            inst_map[freq_str] = converted
    return engine_bars
