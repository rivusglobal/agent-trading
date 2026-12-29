"""The label a regenerated (not admitted) signal artifact carries in its ``.meta.json``."""

from __future__ import annotations

from dataclasses import dataclass

#: The ``.meta.json`` key. ``save_signal_scores`` carries it across later writes.
REGENERATION_META_FIELD = "regeneration"


@dataclass(frozen=True)
class SignalRegeneration:
    """Declares that the artifact was rebuilt by a replay, not produced by the admitted eval."""

    source: str
    universe: tuple[str, ...]
    code_hash: str
    regenerated_at: str

    def to_meta(self) -> dict[str, object]:
        return {
            "source": self.source,
            "universe": list(self.universe),
            "code_hash": self.code_hash,
            "regenerated_at": self.regenerated_at,
        }
