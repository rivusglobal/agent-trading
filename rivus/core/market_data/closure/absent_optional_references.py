"""Record optional reference instruments that had no bars in the window."""

from __future__ import annotations

import dataclasses
import logging
from typing import TYPE_CHECKING, Collection

from rivus.core.market_data.closure.universe_skip import display_id

if TYPE_CHECKING:
    from rivus.core.infra.config.rivus_config import RivusConfig

logger = logging.getLogger(__name__)


def record_absent_optional_references(
    config: "RivusConfig", instrument_ids: Collection[str]
) -> None:
    """Stamp ``instrument_ids`` on the result metadata and drop them from the config's references.

    They are not part of the traded universe, so the universe skip threshold never sees them.
    A config without result metadata cannot carry the record, so it fails instead of being silent.
    """
    if not instrument_ids:
        return
    metadata = config.backtest_result_metadata
    if metadata is None:
        raise RuntimeError(
            "optional references had no bars but the config carries no backtest_result_metadata "
            f"to record them on (strategy {config.strategy_name!r})"
        )
    absent = tuple(sorted({*(metadata.absent_optional_references or ()), *instrument_ids}))
    logger.warning(
        "optional_reference_absent",
        extra={"instrument_ids": [display_id(i) for i in absent]},
    )
    config.backtest_result_metadata = dataclasses.replace(
        metadata, absent_optional_references=absent
    )
    config.drop_reference_instruments(set(instrument_ids))
