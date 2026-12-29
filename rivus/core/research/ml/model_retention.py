"""Which models of one training job are non-final intermediates that can be archived.

A walk-forward training job saves one model per fold. Only the last-trained model of a job is
its result; the earlier folds are intermediates. Archiving never deletes: the caller marks each
returned id ARCHIVED, which is reversible.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True)
class TrainedModelRef:
    """The fields of a stored model that retention needs."""

    model_id: str
    training_job_id: str
    trained_at: str
    is_promoted: bool
    is_archived: bool


def final_model_ids(models: Iterable[TrainedModelRef]) -> frozenset[str]:
    """The final model of each training job: latest ``trained_at`` (ties: greatest ``model_id``)."""
    by_job: dict[str, list[TrainedModelRef]] = defaultdict(list)
    for model in models:
        by_job[model.training_job_id].append(model)
    return frozenset(
        max(job_models, key=lambda m: (m.trained_at, m.model_id)).model_id
        for job_models in by_job.values()
    )


def select_intermediates_to_archive(
    models: Iterable[TrainedModelRef], protected_model_ids: frozenset[str]
) -> tuple[str, ...]:
    """Ids (sorted) of the models to archive."""
    model_list = list(models)
    final = final_model_ids(model_list)
    return tuple(
        sorted(
            m.model_id
            for m in model_list
            if m.model_id not in final
            and m.model_id not in protected_model_ids
            and not m.is_promoted
            and not m.is_archived
        )
    )
