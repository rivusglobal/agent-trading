"""FeatureGroup dataclass and FeatureGroupRunner for batch feature computation."""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Literal, Optional, Protocol, runtime_checkable

import numpy as np

from rivus.core.research.features.formula.engine import FormulaEngine


@runtime_checkable
class _FeatureModule(Protocol):
    """What a ``python_code`` feature group's module defines."""

    def calculate_features(self, data_dict: dict) -> list[np.ndarray]: ...

    def get_feature_names(self) -> list[str]: ...


@dataclass(frozen=True)
class FeatureGroup:
    """Defines a group of features to compute together."""

    name: str
    mode: Literal["formula", "python_code"]
    formulas: Optional[tuple[str, ...]] = None
    module_path: Optional[str] = None


class FeatureGroupRunner:
    """Runs a FeatureGroup against a data dict."""

    _engine = FormulaEngine()

    @classmethod
    def run(cls, group: FeatureGroup, data_dict: dict) -> tuple[list[np.ndarray], list[str]]:
        """Compute features for a group."""
        if group.mode == "formula":
            return cls._run_formula(group, data_dict)
        elif group.mode == "python_code":
            return cls._run_python_code(group, data_dict)
        else:
            raise ValueError(f"Unknown mode: {group.mode}")

    @classmethod
    def _run_formula(
        cls, group: FeatureGroup, data_dict: dict
    ) -> tuple[list[np.ndarray], list[str]]:
        if group.formulas is None:
            raise ValueError(f"FeatureGroup '{group.name}' in formula mode requires formulas")
        arrays = cls._engine.evaluate_batch(list(group.formulas), data_dict)
        names = [f"{group.name}_{i}" for i in range(len(group.formulas))]
        return arrays, names

    @classmethod
    def _run_python_code(
        cls, group: FeatureGroup, data_dict: dict
    ) -> tuple[list[np.ndarray], list[str]]:
        if group.module_path is None:
            raise ValueError(
                f"FeatureGroup '{group.name}' in python_code mode requires module_path"
            )
        module = importlib.import_module(group.module_path)
        if not isinstance(module, _FeatureModule):
            raise TypeError(
                f"Module '{group.module_path}' must define "
                f"calculate_features() and get_feature_names()"
            )
        arrays = module.calculate_features(data_dict)
        names = module.get_feature_names()
        return arrays, names
