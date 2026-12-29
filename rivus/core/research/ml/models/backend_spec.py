"""Declarative hyperparameter descriptors for model backends."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class HyperparamType(StrEnum):
    """Value type of a tunable hyperparameter."""

    INT = "int"
    FLOAT = "float"
    CATEGORICAL = "categorical"


@dataclass(frozen=True)
class HyperparamSpec:
    """A tunable hyperparameter of a model backend; ``minimum`` / ``maximum`` are inclusive."""

    name: str
    param_type: HyperparamType
    default: float | int | str
    minimum: float | int | None = None
    maximum: float | int | None = None
    choices: tuple[str, ...] = ()
    description: str = ""
    aliases: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        """Serialize to a JSON-safe dict for the setup surface."""
        payload: dict[str, object] = {
            "name": self.name,
            "type": self.param_type.value,
            "default": self.default,
            "description": self.description,
        }
        if self.minimum is not None:
            payload["minimum"] = self.minimum
        if self.maximum is not None:
            payload["maximum"] = self.maximum
        if self.choices:
            payload["choices"] = list(self.choices)
        if self.aliases:
            payload["aliases"] = list(self.aliases)
        return payload


@dataclass(frozen=True)
class BackendSpec:
    """Declarative description of a registered model backend."""

    backend_value: str
    label: str
    hyperparameters: tuple[HyperparamSpec, ...]

    def to_dict(self) -> dict[str, object]:
        """Serialize to a JSON-safe dict for the setup surface."""
        return {
            "backend": self.backend_value,
            "label": self.label,
            "hyperparameters": [hp.to_dict() for hp in self.hyperparameters],
        }
