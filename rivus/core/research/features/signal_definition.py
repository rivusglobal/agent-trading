"""Signal Definition"""

import hashlib
from dataclasses import dataclass
from typing import Any, Tuple


class SignalDefinitionMismatchError(ValueError):
    """Raised when a persisted signal definition does not match the expected definition."""

    pass


# Params skipped when building the descriptive filename stem (naming scheme v2).
# These are environment/universe parameters that don't distinguish the signal formula.
_STEM_SKIP_PARAMS = frozenset({"instruments", "frequency"})


@dataclass(frozen=True)
class SignalDefinition:
    """Immutable identity for an alpha signal."""

    name: str
    formula_string: str
    description: str
    family: str
    params: Tuple[Any, ...]  # immutable; validated in __post_init__

    def __post_init__(self) -> None:
        if not isinstance(self.params, tuple):
            raise TypeError("params must be a tuple, got: " + type(self.params).__name__)

    @property
    def formula_hash(self) -> str:
        """SHA-256[:12] of formula_string — stable, content-addressable identifier."""
        return hashlib.sha256(self.formula_string.encode()).hexdigest()[:12]

    @property
    def feature_filename_stem(self) -> str:
        """Descriptive filename stem per naming scheme v2."""
        param_dict = dict(self.params)
        parts = []
        for k in sorted(param_dict):
            if k in _STEM_SKIP_PARAMS:
                continue
            v = param_dict[k]
            if isinstance(v, float):
                formatted = f"{v:.6f}".rstrip("0")
                if formatted.endswith("."):
                    formatted += "0"  # keep at least one digit: 1.0 -> "1p0", 0.0 -> "0p0"
                v_str = formatted.replace(".", "p")
            else:
                v_str = str(v)
            parts.append(f"{k}{v_str}")
        slug = "_".join(parts)
        return f"feature_{self.family}_{slug}_{self.formula_hash}"
