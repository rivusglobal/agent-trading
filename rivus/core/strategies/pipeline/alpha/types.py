"""Small value types and enums of ``rivus.core.strategies.pipeline.alpha``."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from rivus.core.market_data.local_file_io import require_local_file_io
from rivus.core.market_data.paths import alpha_source_local_root
from rivus.core.strategies.pipeline.alpha.errors import AlphaSourceNotStagedError
from rivus.core.strategies.pipeline.constant import ALPHA_SOURCE_PINS_FILENAME


@dataclass(frozen=True)
class AlphaOmission:
    """One alpha's gap in a blend: ``instrument_count`` unscored since ``first_omitted_at``."""

    instrument_count: int
    first_omitted_at: datetime


@dataclass(frozen=True)
class AlphaSourcePin:
    """``file`` is relative to the staged source root; ``code_hash`` is the sha256 hex digest
    of its bytes as the pool row admitted them; ``lookback_bars`` is the history the family
    needs, resolved by the parent without importing the source."""

    alpha_id: str
    file: str
    class_name: str
    code_hash: str
    lookback_bars: int


@dataclass(frozen=True)
class AlphaSourcePins:
    """The staged root and its pins, read from ``pins.json``; no source is imported here."""

    root: Path
    pins: dict[str, AlphaSourcePin]

    @classmethod
    def from_environment(cls) -> AlphaSourcePins:
        """Read the pin map under ``RIVUS_ALPHA_SOURCE_ROOT``; unset or missing raises."""
        configured = alpha_source_local_root()
        if configured is None:
            raise AlphaSourceNotStagedError(
                "RIVUS_ALPHA_SOURCE_ROOT is not set: the trusted parent staged no pool alpha "
                "source for this inline blend"
            )
        root = Path(configured).resolve()
        pins_path = root / ALPHA_SOURCE_PINS_FILENAME
        if not pins_path.is_file():
            raise AlphaSourceNotStagedError(f"no {ALPHA_SOURCE_PINS_FILENAME} under {root}")
        # Boundary adapter: pins.json is written by the trusted parent.
        file_port = require_local_file_io()
        raw = json.loads(file_port.read_bytes(pins_path))
        return cls(
            root=root,
            pins={
                alpha_id: AlphaSourcePin(
                    alpha_id=alpha_id,
                    file=entry["file"],
                    class_name=entry["class_name"],
                    code_hash=entry["code_hash"],
                    lookback_bars=entry["lookback_bars"],
                )
                for alpha_id, entry in raw["alphas"].items()
            },
        )

    def pin(self, alpha_id: str) -> AlphaSourcePin:
        if alpha_id not in self.pins:
            raise AlphaSourceNotStagedError(
                f"alpha {alpha_id} has no pinned source under {self.root}"
            )
        return self.pins[alpha_id]

    def max_lookback_bars(self, alpha_ids: tuple[str, ...]) -> int:
        """The deepest history any of ``alpha_ids`` needs."""
        return max(self.pin(alpha_id).lookback_bars for alpha_id in alpha_ids)
