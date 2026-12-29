"""The reproducibility stamp recorded with every persisted backtest result."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, fields
from typing import Iterable, Mapping

from rivus.core.backtesting.reproducibility.constant import DataManifestStatus
from rivus.core.backtesting.reproducibility.types import NbaGameExclusion, StampAgentBackend
from rivus.core.contracts.constant import FeedId
from rivus.core.contracts.feed_delays import feed_delays_from_dict, feed_delays_to_dict
from rivus.core.infra.numeric_coerce import to_float, to_int
from rivus.core.infra.storage.block_field import (
    enum_value,
    funding_flag,
    optional_stored_text,
    require_mapping,
    stored_list,
    stored_text,
)
from rivus.core.market_data.closure.staged_data_manifest import StagedDataManifest
from rivus.core.trading.engine.fee.model import FeeModelConfig, fee_model_from_dict
from rivus.core.trading.engine.venue.fee_schedule import VenueFeeSchedule


def universe_sha256(instrument_ids: Iterable[str]) -> str:
    """SHA-256 hex of the canonical universe form.

    Canonical form: ids sorted by codepoint, joined with newlines (no trailing one), UTF-8.
    """
    return hashlib.sha256("\n".join(sorted(instrument_ids)).encode("utf-8")).hexdigest()


def _nba_exclusion(raw: object) -> NbaGameExclusion:
    row = require_mapping(raw, "nba_games_excluded")
    return NbaGameExclusion(
        stored_text(row["instrument_id"]),
        stored_text(row["reason"]),
        stored_text(row.get("detail", "")),
    )


@dataclass(frozen=True)
class ReproducibilityStamp:
    """Everything known at result-record time that determines a result.

    ``None`` means "not recorded" or unset, never a substituted value. The universe is a
    count plus hash so rolling prediction universes stay small.
    """

    engine_build_hash: str | None
    strategy_source_code_hash: str | None
    strategy_closure_hash: str | None
    fees_bps: float
    fees_maker_bps: float | None
    fee_model: FeeModelConfig | None  # takes precedence over the bps fields
    slippage_bps: float
    universe_count: int
    universe_sha256: str
    window_start: str
    window_end: str
    bar_frequencies: tuple[str, ...]  # sorted
    primary_frequency: str | None
    cloud_backend: str | None
    store_backend: str | None
    agent_backend: StampAgentBackend | None  # None: campaign driver recorded none / older stamp
    data_manifest_status: DataManifestStatus
    data_manifest: StagedDataManifest | None  # None only on legacy stamps (UNAVAILABLE)
    # Every per-market schedule a VENUE_SCHEDULE run priced fills from,
    # ordered by condition id; () for any other fee model. None only on stamps
    # stored before the field existed ("not recorded", never an empty claim).
    fee_schedules_assumed: tuple[VenueFeeSchedule, ...] | None
    # NBA games requested vs dropped (no venue resolution), named, so a result over a
    # reduced universe says which games are missing. () / 0 for a run with no NBA game; None
    # only on stamps stored before the field existed ("not recorded").
    nba_games_requested: int | None = None
    nba_games_excluded: tuple[NbaGameExclusion, ...] | None = None
    # The publication delay each feed was run with (0 = not modelled); None only on stamps stored
    # before the field existed ("not recorded").
    feed_delay_seconds: dict[FeedId, int] | None = None
    # Whether the run charged perp funding (False: its P&L excludes funding); None only on
    # stamps stored before the field existed ("not recorded").
    charge_perp_funding: bool | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "engine_build_hash": self.engine_build_hash,
            "strategy_source_code_hash": self.strategy_source_code_hash,
            "strategy_closure_hash": self.strategy_closure_hash,
            "fees_bps": self.fees_bps,
            "fees_maker_bps": self.fees_maker_bps,
            "fee_model": None if self.fee_model is None else self.fee_model.to_dict(),
            "slippage_bps": self.slippage_bps,
            "universe_count": self.universe_count,
            "universe_sha256": self.universe_sha256,
            "window_start": self.window_start,
            "window_end": self.window_end,
            "bar_frequencies": list(self.bar_frequencies),
            "primary_frequency": self.primary_frequency,
            "cloud_backend": self.cloud_backend,
            "store_backend": self.store_backend,
            "agent_backend": None if self.agent_backend is None else self.agent_backend.value,
            "data_manifest_status": self.data_manifest_status.value,
            "data_manifest": None if self.data_manifest is None else self.data_manifest.to_dict(),
            "fee_schedules_assumed": (
                None
                if self.fee_schedules_assumed is None
                else [schedule.to_dict() for schedule in self.fee_schedules_assumed]
            ),
            "nba_games_requested": self.nba_games_requested,
            "nba_games_excluded": (
                None
                if self.nba_games_excluded is None
                else [
                    {"instrument_id": g.instrument_id, "reason": g.reason}
                    | ({"detail": g.detail} if g.detail else {})
                    for g in self.nba_games_excluded
                ]
            ),
            "feed_delay_seconds": (
                None
                if self.feed_delay_seconds is None
                else feed_delays_to_dict(self.feed_delay_seconds)
            ),
            "charge_perp_funding": self.charge_perp_funding,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> ReproducibilityStamp:  # summary-row boundary
        """Strict: a missing key raises ``KeyError``, an unknown key ``ValueError``."""
        unknown = set(data) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown reproducibility stamp keys: {sorted(unknown)}")
        raw_fee_model = data["fee_model"]
        raw_maker = data["fees_maker_bps"]
        raw_manifest = data["data_manifest"]
        raw_backend = data["agent_backend"]
        # A stored stamp that predates the field has no key: legacy marker None.
        raw_schedules = data.get("fee_schedules_assumed")  # legacy stamp
        raw_excluded = data.get("nba_games_excluded")  # legacy stamp
        raw_requested = data.get("nba_games_requested")  # legacy stamp
        raw_delays = data.get("feed_delay_seconds")  # legacy stamp
        raw_funding = data.get("charge_perp_funding")  # legacy stamp
        status = enum_value(DataManifestStatus)(data["data_manifest_status"])
        manifest = (
            None
            if raw_manifest is None
            else StagedDataManifest.from_dict(require_mapping(raw_manifest, "data_manifest"))
        )
        if manifest is None:
            if status is not DataManifestStatus.UNAVAILABLE:
                raise ValueError(f"stamp status {status.value} requires a data_manifest")
        elif manifest.status is not status:
            raise ValueError(
                f"stamp data_manifest_status {status.value} != manifest status "
                f"{manifest.status.value}"
            )
        return cls(
            engine_build_hash=optional_stored_text(data["engine_build_hash"]),
            strategy_source_code_hash=optional_stored_text(data["strategy_source_code_hash"]),
            strategy_closure_hash=optional_stored_text(data["strategy_closure_hash"]),
            fees_bps=to_float(data["fees_bps"]),
            fees_maker_bps=None if raw_maker is None else to_float(raw_maker),
            fee_model=(
                None
                if raw_fee_model is None
                else fee_model_from_dict(require_mapping(raw_fee_model, "fee_model"))
            ),
            slippage_bps=to_float(data["slippage_bps"]),
            universe_count=to_int(data["universe_count"]),
            universe_sha256=stored_text(data["universe_sha256"]),
            window_start=stored_text(data["window_start"]),
            window_end=stored_text(data["window_end"]),
            bar_frequencies=tuple(stored_text(f) for f in stored_list(data["bar_frequencies"])),
            primary_frequency=optional_stored_text(data["primary_frequency"]),
            cloud_backend=optional_stored_text(data["cloud_backend"]),
            store_backend=optional_stored_text(data["store_backend"]),
            agent_backend=(
                None if raw_backend is None else enum_value(StampAgentBackend)(raw_backend)
            ),
            data_manifest_status=status,
            data_manifest=manifest,
            fee_schedules_assumed=(
                None
                if raw_schedules is None
                else tuple(
                    VenueFeeSchedule.from_dict(require_mapping(row, "venue_fee_schedule"))
                    for row in stored_list(raw_schedules)
                )
            ),
            nba_games_requested=None if raw_requested is None else to_int(raw_requested),
            nba_games_excluded=(
                None
                if raw_excluded is None
                else tuple(_nba_exclusion(row) for row in stored_list(raw_excluded))
            ),
            feed_delay_seconds=(
                None
                if raw_delays is None
                else feed_delays_from_dict(require_mapping(raw_delays, "feed_delay_seconds"))
            ),
            charge_perp_funding=funding_flag(raw_funding),
        )
