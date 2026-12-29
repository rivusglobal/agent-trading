"""How much of a run's traded contract life rests on the venue's close, not Gamma's ``endDate``.

A label, never a gate.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import timedelta

from rivus.core.prediction_markets.contracts.prediction_contract_spec import PredictionContractSpec
from rivus.core.prediction_markets.contracts.types import LifeEndSource
from rivus.core.research.analysis.constant import CONTRACT_LIFE_FIDELITY_MAX_ROWS, SECONDS_PER_DAY
from rivus.core.trading.engine.contract.life_types import ExtendedLifeRow, LifeFidelityRun
from rivus.core.trading.engine.direction_settlement import is_venue_settled_event_contract


def life_extended(spec: PredictionContractSpec) -> bool:
    """True when the venue close put the life end after Gamma's ``endDate``."""
    return (
        spec.life_end_source is LifeEndSource.VENUE_CLOSED_TIME
        and spec.life_end is not None
        and spec.life_end > spec.expiry
    )


@dataclass(frozen=True)
class ContractLifeFidelity:
    gamma_end_date_count: int
    venue_closed_time_count: int
    extended_count: int
    extended: tuple[ExtendedLifeRow, ...]
    max_extension: timedelta | None
    max_carried: timedelta | None
    # Settlement buckets over every terminal sweep (mid-run resolution settlements included), from
    # the engine's settlement counters; ``settled_at_mark`` counts event contracts only. The
    # counters are not checkpointed, so after a restore they cover the restored segment only.
    settled_at_payout_in_window: int
    settled_at_payout_after_window: int
    settled_at_mark: int
    # True for a checkpoint-restored run: earlier segments' bars and settlement counts are not
    # carried. A present ``carried_from`` is still exact (a later bar wins); None is unknown.
    # The three settlement counts above are segment-only.
    carried_partial: bool

    @property
    def extended_life_present(self) -> bool:
        return self.extended_count > 0

    @classmethod
    def from_run(
        cls,
        *,
        run: LifeFidelityRun,
        specs: Mapping[str, PredictionContractSpec],
    ) -> ContractLifeFidelity:
        traded = sorted(
            instrument_id
            for instrument_id in set(run.traded_instrument_ids)
            if instrument_id in specs and is_venue_settled_event_contract(specs[instrument_id])
        )
        venue = [i for i in traded if specs[i].life_end_source is LifeEndSource.VENUE_CLOSED_TIME]
        rows: list[ExtendedLifeRow] = []
        for instrument_id in venue:
            spec = specs[instrument_id]
            if spec.life_end is None or not life_extended(spec):
                continue
            carried_from = run.last_volume_bar.get(instrument_id)
            rows.append(
                ExtendedLifeRow(
                    instrument_id=instrument_id,
                    extension=spec.life_end - spec.expiry,
                    life_end=spec.life_end,
                    carried_from=carried_from,
                    carried=(
                        None
                        if carried_from is None
                        else min(spec.life_end, run.run_end) - carried_from
                    ),
                )
            )
        carried = [row.carried for row in rows if row.carried is not None]
        listed = sorted(rows, key=lambda row: (-row.extension, row.instrument_id))
        return cls(
            gamma_end_date_count=len(traded) - len(venue),
            venue_closed_time_count=len(venue),
            extended_count=len(rows),
            extended=tuple(listed[:CONTRACT_LIFE_FIDELITY_MAX_ROWS]),
            max_extension=max((row.extension for row in rows), default=None),
            max_carried=max(carried, default=None),
            settled_at_payout_in_window=run.settled_at_payout_in_window,
            settled_at_payout_after_window=run.settled_at_payout_after_window,
            settled_at_mark=run.settled_at_mark,
            carried_partial=run.carried_partial,
        )

    def to_block(self) -> dict[str, object]:  # backtest summary boundary
        return {
            "traded_by_life_end_source": {
                LifeEndSource.GAMMA_END_DATE.value: self.gamma_end_date_count,
                LifeEndSource.VENUE_CLOSED_TIME.value: self.venue_closed_time_count,
            },
            "extended_life_present": self.extended_life_present,
            "extended_count": self.extended_count,
            "extended_omitted": self.extended_count - len(self.extended),
            "max_extension_days": _days(self.max_extension),
            "max_carried_days": _days(self.max_carried),
            "carried_partial": self.carried_partial,
            "extended": [
                {
                    "instrument_id": row.instrument_id,
                    "extension_days": _days(row.extension),
                    "life_end": row.life_end.isoformat(),
                    "carried_from": (
                        None if row.carried_from is None else row.carried_from.isoformat()
                    ),
                    "carried_days": _days(row.carried),
                }
                for row in self.extended
            ],
            "settled_at_payout_in_window": self.settled_at_payout_in_window,
            "settled_at_payout_after_window": self.settled_at_payout_after_window,
            "settled_at_mark": self.settled_at_mark,
        }


def _days(span: timedelta | None) -> float | None:
    return None if span is None else span.total_seconds() / SECONDS_PER_DAY
