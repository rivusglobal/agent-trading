"""Small value types and enums of ``rivus.core.research.analysis.alpha``."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Final


@dataclass(frozen=True)
class AlphaEvalRoots:
    config_path: str | None = None
    bar_root: Path | None = None
    basket_root: Path | None = None
    fields_root: Path | None = None


NO_EVAL_ROOTS: Final[AlphaEvalRoots] = AlphaEvalRoots()
