"""Errors of ``rivus.core.research.ml``."""

from __future__ import annotations


class InsufficientDataError(ValueError):
    """Raised when there are too few training samples to train a model."""


class MetaLearnerAllFoldsFailedError(RuntimeError):
    """Raised instead of returning ``None``: failing folds are not "not enough data".

    The message carries error classes only: a lightgbm message can echo data values.
    """

    def __init__(self, skipped_folds: list[dict]) -> None:
        self.skipped_folds = [dict(fold) for fold in skipped_folds]
        detail = ", ".join(f"fold {f['fold_idx']}: {f['error_class']}" for f in self.skipped_folds)
        super().__init__(
            f"meta-learner training failed in every attempted fold ({detail}); this is a training "
            "failure (check the hyperparameters and the data), not an insufficient-data result"
        )
