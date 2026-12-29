"""Feature loading and training-matrix assembly for MLTrainer.

``FeatureBuilder`` owns no mutable state; loaders cache on ``MLTrainer`` so builders
over one trainer share the cache.
"""

from __future__ import annotations

import logging
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from rivus.core.infra.storage.alpha_identity import OwnerSegment
from rivus.core.market_data.bars.bar_builder import FREQUENCY_DELTAS, Frequency
from rivus.core.market_data.catalog.index_membership import MembershipSchedule
from rivus.core.market_data.errors.code import stored_class_name
from rivus.core.research.analysis.rank import average_ranks
from rivus.core.research.features.alpha.pool_feature_loader import (
    AlphaPoolFeatureLoader,
    AlphaPoolSource,
)
from rivus.core.research.ml.constant import (
    MEDMAD_ROLL_CAP,
    MIN_TRAINING_INSTRUMENTS,
    MIN_TRAINING_WINDOW_COVERAGE_DAYS,
    RAW_OHLCV_FEATURE_NAMES,
)
from rivus.core.research.ml.errors import InsufficientDataError
from rivus.core.research.ml.feature.types import FeatureRankTies
from rivus.core.research.ml.label.embargo import required_embargo_bars
from rivus.core.research.ml.training_kinds import FeatureSourceKind

if TYPE_CHECKING:  # pragma: no cover — typing only
    from rivus.core.research.ml.trainer import MLTrainer

logger = logging.getLogger(__name__)

#: Instrument ids named in one structured log line (the count is always logged in full).
SKIPPED_INSTRUMENTS_LOG_CAP = 50

#: Consecutive bar-hydration failures after which the load stops: a systemic fault (auth, quota,
#: outage), not one bad symbol.
MAX_CONSECUTIVE_HYDRATION_FAILURES = 5


def _bars_cover_requested_window(
    bars: list, start: datetime, end: datetime, frequency: str
) -> bool:
    """Return True when cached bars cover the requested training-label window
    (both start and end), within the same per-frequency tolerance used for
    the end check.
    """
    if not bars:
        return False
    tol = {
        "1h": timedelta(hours=1),
        "4h": timedelta(hours=4),
        "1d": timedelta(days=1),
    }.get(frequency, timedelta(hours=1))
    return bars[0].timestamp <= start + tol and bars[-1].timestamp >= end - tol


def _bar_frequency_by_instrument(config: dict, instruments: List[str], default_frequency: str):
    """Return a uniform frequency map; mixed instrument clocks are not supported yet."""
    if (
        "bar_frequencies_by_instrument" not in config
        or config["bar_frequencies_by_instrument"] is None
    ):
        return {instrument_id: default_frequency for instrument_id in instruments}
    raw_frequencies = config["bar_frequencies_by_instrument"]
    mismatched = {
        instrument_id: str(raw_frequencies[instrument_id])
        for instrument_id in instruments
        if instrument_id in raw_frequencies
        and str(raw_frequencies[instrument_id]) != default_frequency
    }
    if mismatched:
        raise ValueError(
            "Mixed per-instrument bar frequencies are not supported yet. "
            f"Use the global bar_frequency={default_frequency!r} for every instrument; "
            f"mismatched entries: {mismatched}"
        )
    return {
        instrument_id: (
            str(raw_frequencies[instrument_id])
            if instrument_id in raw_frequencies
            else default_frequency
        )
        for instrument_id in instruments
    }


class FeatureBuilder:
    """Feature loading + training-matrix construction. The trainer back-reference supplies
    only configuration and shared store/cache state.
    """

    def __init__(self, trainer: "MLTrainer") -> None:
        self._t = trainer

    def in_sample_label_drop(self) -> int:
        """Bars dropped from the end of a fold so the last IS label does not read OOS."""
        return required_embargo_bars(int(self._t._label_horizon), self._t.entry_lag_bars)

    def select_features(self, x: np.ndarray, y: np.ndarray) -> List[int]:
        """Stage-1 quick LGB to rank features by gain, return sorted top-k indices."""
        import lightgbm as lgb

        t = self._t
        n_total = x.shape[1]
        if t._fs_top_k >= n_total:
            return list(range(n_total))

        # Subsample first 20% (chronological, no lookahead)
        n_sub = max(1, int(len(x) * 0.2))
        x_sub = x[:n_sub]
        y_sub = y[:n_sub]

        # Stage-1 params: fast exploration with lr=0.2
        objective = "binary" if t._label_type == "binary" else "regression"
        params_s1 = {
            "objective": objective,
            "num_leaves": t._hyperparams["num_leaves"],
            "max_depth": t._hyperparams["max_depth"],
            "learning_rate": 0.2,
            "feature_fraction": t._hyperparams["feature_fraction"],
            "bagging_fraction": t._hyperparams["bagging_fraction"],
            "bagging_freq": 1,
            "lambda_l1": t._hyperparams["lambda_l1"],
            "lambda_l2": t._hyperparams["lambda_l2"],
            "min_child_samples": t._hyperparams["min_child_samples"],
            "verbose": -1,
        }

        ds = lgb.Dataset(x_sub, label=y_sub, free_raw_data=False)
        booster = lgb.train(params_s1, ds, num_boost_round=t._fs_iterations)

        importance = booster.feature_importance(importance_type="gain")
        top_indices = sorted(np.argsort(importance)[-t._fs_top_k :].tolist())
        return top_indices

    def get_feature_names(self) -> List[str]:
        """Return the training-matrix column names, per selected source.

        Same source order as ``load_features`` -- raw OHLCV first, then
        alpha-pool names in IC-descending order -- so names line up with
        the joined column order.
        """
        t = self._t
        names: List[str] = []
        if FeatureSourceKind.RAW_OHLCV in t._feature_set:
            names.extend(RAW_OHLCV_FEATURE_NAMES)
        if FeatureSourceKind.ALPHA_POOL in t._feature_set:
            # Loading is cheap (cached after the first call) and the loader is
            # what knows the resolved column names.
            self.load_alpha_pool_features()
            if t._alpha_pool_loader is not None:
                names.extend(t._alpha_pool_loader.feature_names())
        return names

    def load_alpha_pool_features(self) -> Dict[str, pd.DataFrame]:
        """Load alpha pool signal features (lazy, cached on trainer).

        only ever reached when ``FeatureSourceKind.ALPHA_POOL`` is in
        ``t._feature_set`` -- the selection gate lives in the callers
        (``load_features``/``feature_names``), not here.

        Restricted to ``t._alpha_signal_ids``; a requested id absent from the
        pool raises rather than silently yielding a narrower matrix.
        """
        t = self._t
        if t._alpha_pool_feature_dfs is not None:
            return t._alpha_pool_feature_dfs

        loader = AlphaPoolFeatureLoader(
            AlphaPoolSource(pools_path=t._alpha_pool_path, entries=t._alpha_pool_entries),
            top_n=t._alpha_pool_top_n,
            allowed_signal_ids=t._alpha_signal_ids,
            owner=OwnerSegment.from_user_id(t._user_id),
        )
        t._alpha_pool_loader = loader
        # SO-13: training skips a bad alpha loudly
        pool_dfs = loader.load_per_instrument(strict=False)
        self._warn_uncovered_instruments(pool_dfs)
        t._alpha_pool_feature_dfs = pool_dfs
        return t._alpha_pool_feature_dfs

    def _warn_uncovered_instruments(self, pool_dfs: Dict[str, pd.DataFrame]) -> None:
        """Log the universe instruments the selected signals do not cover (SO-13).

        They are left out of the panel, not fatal: ``resolve_qualifying_instruments`` reports
        them as dropped and ``require_min_qualifying_instruments`` fails the run only below
        ``MIN_TRAINING_INSTRUMENTS``.
        """
        missing = sorted(inst for inst in self._t._instruments if inst not in pool_dfs)
        if missing:
            logger.warning(
                "ml_alpha_pool_instruments_uncovered",
                extra={
                    "uncovered_count": len(missing),
                    "uncovered": missing[:SKIPPED_INSTRUMENTS_LOG_CAP],
                    "universe_size": len(self._t._instruments),
                },
            )

    def load_raw_ohlcv_features(self) -> Dict[str, pd.DataFrame]:
        """Load raw OHLCV bar columns as ML features."""
        t = self._t
        if t._raw_ohlcv_feature_dfs is not None:
            return t._raw_ohlcv_feature_dfs
        t._raw_ohlcv_feature_dfs = self.extract_full_ohlcv(t._load_training_bars())
        return t._raw_ohlcv_feature_dfs

    @staticmethod
    def extract_full_ohlcv(
        bars_by_instrument: Dict[str, list],
    ) -> Dict[str, pd.DataFrame]:
        """Convert {inst: [Bar, ...]} -> {inst: DataFrame(open/high/low/close/volume)}."""
        frames: Dict[str, pd.DataFrame] = {}
        for inst, bars in bars_by_instrument.items():
            if not bars:
                continue
            frames[inst] = pd.DataFrame(
                {
                    name: np.array(
                        [float(getattr(b, name)) for b in bars],
                        dtype=np.float64,
                    )
                    for name in RAW_OHLCV_FEATURE_NAMES
                },
                index=pd.DatetimeIndex([b.timestamp for b in bars]),
            )
        return frames

    def load_features(self) -> Dict[str, pd.DataFrame]:
        """Load per-instrument feature DataFrames from the selected sources.

        Raw OHLCV is checked first so that, when both sources are selected, it
        drives the joined index (bars are the denser, more reliable series);
        alpha-pool columns fill in where timestamps match and are NaN otherwise.
        """
        t = self._t
        per_source: List[Dict[str, pd.DataFrame]] = []
        if FeatureSourceKind.RAW_OHLCV in t._feature_set:
            per_source.append(self.load_raw_ohlcv_features())
        if FeatureSourceKind.ALPHA_POOL in t._feature_set:
            per_source.append(self.load_alpha_pool_features())

        feature_dfs: Dict[str, pd.DataFrame] = {}
        for inst in t._instruments:
            frames = [dfs[inst] for dfs in per_source if inst in dfs]
            if not frames:
                # Dropped instruments are reported by
                # resolve_qualifying_instruments/require_min_qualifying_instruments.
                continue
            merged = frames[0]
            for extra in frames[1:]:
                merged = merged.join(extra, how="left")
            feature_dfs[inst] = merged
        logger.info(
            "Loaded features for %d/%d instruments from sources %s.",
            len(feature_dfs),
            len(t._instruments),
            sorted(kind.value for kind in t._feature_set),
        )
        return feature_dfs

    def load_training_bars(self) -> Dict[str, list]:
        """Load bars per instrument for the training window via the tiered cache.

        Defaults to fetch_bars_from_cache (NOT fetch_bars) so that the trainer
        is an offline/reproducible pipeline. When the owning trainer explicitly
        sets allow_bar_fetch_on_cache_miss=True, cache misses/partial coverage
        (start or end of the requested window not covered) are hydrated via
        ``prewarm_bar_cache`` (the governed, coalesced head-depth
        mechanism) and re-read from the cache before training.
        """
        t = self._t
        start_dt = datetime.fromisoformat(t._feature_start).replace(tzinfo=timezone.utc)
        feature_end_dt = datetime.fromisoformat(t._feature_end).replace(tzinfo=timezone.utc)

        source = t._bar_source

        inst_ranges: Dict[str, Optional[Tuple[datetime, datetime]]] = {}
        last_ts_list: List[datetime] = []
        frequency_by_instrument = _bar_frequency_by_instrument(
            t._config,
            t._instruments,
            t._bar_frequency,
        )
        for inst in t._instruments:
            rng = source.available_range(inst, frequency_by_instrument[inst])
            inst_ranges[inst] = rng
            if rng is not None:
                last_ts_list.append(rng[1])

        if t._allow_bar_fetch_on_cache_miss:
            # Rivus launch jobs opt into source hydration, so do not shorten the
            # label window to the oldest local cache shard. Partial per-symbol
            # caches are detected below and hydrated to the requested end.
            effective_end = feature_end_dt
        else:
            effective_end = (
                min(feature_end_dt, min(last_ts_list)) if last_ts_list else feature_end_dt
            )
        if effective_end < feature_end_dt:
            # Identify the binding instrument(s) — those whose last_ts equals
            # (or is below) effective_end — so the log explicitly surfaces
            # which symbols are gating the training window.
            binding = [
                inst for inst, r in inst_ranges.items() if r is not None and r[1] <= effective_end
            ]
            logger.info(
                "Bar cache caps effective_end at %s (feature_end=%s, binding instruments: %s)",
                effective_end.date(),
                feature_end_dt.date(),
                binding,
            )

        bars_by_instrument: Dict[str, list] = {}
        hydration_failures = 0
        for inst in t._instruments:
            freq = frequency_by_instrument[inst]
            bars = source.fetch_bars_from_cache(inst, freq, start_dt, effective_end)
            needs_hydration = t._allow_bar_fetch_on_cache_miss and not _bars_cover_requested_window(
                bars, start_dt, effective_end, freq
            )
            if needs_hydration:
                logger.info(
                    "ML bar cache miss/partial for %s @ %s %s→%s; hydrating via prewarm_bar_cache",
                    inst,
                    freq,
                    start_dt.date(),
                    effective_end.date(),
                )
                try:
                    source.hydrate(inst, freq, start_dt, effective_end)
                except Exception as exc:  # per-instrument isolation; not BaseException
                    # Leave the instrument out; the MIN_TRAINING_INSTRUMENTS floor
                    # downstream decides whether enough instruments remain.
                    logger.warning(
                        "ml_training_bar_hydration_failed instrument=%s error_type=%s",
                        inst,
                        stored_class_name(exc),
                    )
                    hydration_failures += 1
                    if hydration_failures >= MAX_CONSECUTIVE_HYDRATION_FAILURES:
                        # A systemic fault (auth, quota, outage) fails every instrument: stop
                        # spending vendor calls instead of walking the whole universe.
                        raise
                    continue
                hydration_failures = 0
                bars = source.fetch_bars_from_cache(inst, freq, start_dt, effective_end)
            bars_by_instrument[inst] = bars
        return bars_by_instrument

    @staticmethod
    def extract_close_prices(
        bars_by_instrument: Dict[str, list],
    ) -> Dict[str, pd.Series]:
        """Convert {inst: [Bar, ...]} → {inst: pd.Series(close)}."""
        close_prices: Dict[str, pd.Series] = {}
        for inst, bars in bars_by_instrument.items():
            if not bars:
                continue
            timestamps = pd.DatetimeIndex([b.timestamp for b in bars])
            closes = np.array([float(b.close) for b in bars], dtype=np.float64)
            close_prices[inst] = pd.Series(closes, index=timestamps)
        return close_prices

    @staticmethod
    def extract_volumes(
        bars_by_instrument: Dict[str, list],
    ) -> Dict[str, pd.Series]:
        """Convert {inst: [Bar, ...]} → {inst: pd.Series(volume)}."""
        volumes: Dict[str, pd.Series] = {}
        for inst, bars in bars_by_instrument.items():
            if not bars:
                continue
            timestamps = pd.DatetimeIndex([b.timestamp for b in bars])
            vols = np.array([float(b.volume) for b in bars], dtype=np.float64)
            volumes[inst] = pd.Series(vols, index=timestamps)
        return volumes

    @staticmethod
    def extract_bar_ohlc(
        bars_by_instrument: Dict[str, list],
    ) -> Dict[str, pd.DataFrame]:
        """Convert {inst: [Bar, ...]} → {inst: pd.DataFrame(high/low/close)}."""
        ohlc: Dict[str, pd.DataFrame] = {}
        for inst, bars in bars_by_instrument.items():
            if not bars:
                continue
            highs: List[float] = []
            lows: List[float] = []
            closes: List[float] = []
            tss: List[pd.Timestamp] = []
            for b in bars:
                highs.append(float(b.high))
                lows.append(float(b.low))
                closes.append(float(b.close))
                tss.append(b.timestamp)
            ohlc[inst] = pd.DataFrame(
                {"high": highs, "low": lows, "close": closes},
                index=pd.DatetimeIndex(tss),
            )
        return ohlc

    def fetch_close_prices(self) -> Dict[str, pd.Series]:
        """Thin wrapper for back-compat with multi-head, diagnostics, and external
        test callers. Production single-head path uses load_training_bars +
        extract_close_prices directly to avoid re-loading bars twice.
        """
        return self.extract_close_prices(self._t._load_training_bars())

    def fetch_bar_ohlc(self) -> Dict[str, pd.DataFrame]:
        """Thin wrapper. See fetch_close_prices for rationale."""
        return self.extract_bar_ohlc(self._t._load_training_bars())

    @staticmethod
    def membership_panel_timestamps(
        feature_dfs: Dict[str, pd.DataFrame],
        membership: MembershipSchedule,
        *,
        start_dt: Optional[pd.Timestamp] = None,
        end_dt: Optional[pd.Timestamp] = None,
    ) -> pd.DatetimeIndex:
        """Timestamps where at least ``min(2, len(feature_dfs))`` active PIT members appear."""
        return FeatureBuilder.membership_timestamps_from_indices(
            {inst: df.index for inst, df in feature_dfs.items()},
            membership,
            start_dt=start_dt,
            end_dt=end_dt,
        )

    @staticmethod
    def membership_timestamps_from_indices(
        indices: Dict[str, pd.DatetimeIndex],
        membership: MembershipSchedule,
        *,
        start_dt: Optional[pd.Timestamp] = None,
        end_dt: Optional[pd.Timestamp] = None,
    ) -> pd.DatetimeIndex:
        """Timestamps where at least ``min(2, len(indices))`` active PIT members have entries."""
        if not indices:
            return pd.DatetimeIndex([])
        counts: Counter[pd.Timestamp] = Counter()
        for inst, idx in indices.items():
            if start_dt is not None or end_dt is not None:
                mask = np.ones(len(idx), dtype=bool)
                if start_dt is not None:
                    mask &= idx >= start_dt
                if end_dt is not None:
                    mask &= idx <= end_dt
                idx = idx[mask]
            if len(idx) == 0:
                continue
            member_mask = FeatureBuilder._instrument_member_mask(inst, idx, membership)
            counts.update(idx[member_mask])
        min_active = min(2, len(indices))
        chosen = sorted(ts for ts, count in counts.items() if count >= min_active)
        return pd.DatetimeIndex(chosen)

    @staticmethod
    def _instrument_member_mask(
        inst: str,
        timestamps: pd.DatetimeIndex,
        membership: MembershipSchedule,
    ) -> np.ndarray:
        """Return bool mask along ``timestamps`` where ``inst`` is an active member."""
        n_ts = len(timestamps)
        if n_ts == 0:
            return np.zeros(0, dtype=bool)
        spans = membership.spans_of(inst)
        if not spans:
            return np.zeros(n_ts, dtype=bool)
        days = timestamps.date
        mask = np.zeros(n_ts, dtype=bool)
        for first, until in spans:
            span_mask = days >= first
            if until is not None:
                span_mask &= days < until
            mask |= span_mask
        return mask

    @staticmethod
    def _membership_mask(
        instruments_present: List[str],
        timestamps: pd.DatetimeIndex,
        membership: MembershipSchedule,
    ) -> np.ndarray:
        """2D ``(n_ts, n_inst)`` per-date index membership mask."""
        mask = np.empty((len(timestamps), len(instruments_present)), dtype=bool)
        for j, inst in enumerate(instruments_present):
            mask[:, j] = FeatureBuilder._instrument_member_mask(inst, timestamps, membership)
        return mask

    def get_training_timestamps(self, feature_dfs: Dict[str, pd.DataFrame]) -> pd.DatetimeIndex:
        """Return timestamps common to all instruments (or PIT panel dates under membership)."""
        t = self._t
        training_start_dt = pd.Timestamp(t._training_start, tz="UTC")
        training_end_dt = pd.Timestamp(t._training_end, tz="UTC")

        if t._universe_membership is not None:
            return self.membership_panel_timestamps(
                feature_dfs,
                t._universe_membership,
                start_dt=training_start_dt,
                end_dt=training_end_dt,
            )

        # Intersect all instrument timestamp sets
        common_idx: Optional[pd.DatetimeIndex] = None
        for df in feature_dfs.values():
            if common_idx is None:
                common_idx = df.index
            else:
                common_idx = common_idx.intersection(df.index)

        if common_idx is None or len(common_idx) == 0:
            return pd.DatetimeIndex([])

        mask = (common_idx >= training_start_dt) & (common_idx <= training_end_dt)
        return common_idx[mask]

    def resolve_qualifying_instruments(
        self, feature_dfs: Dict[str, pd.DataFrame]
    ) -> Tuple[List[str], List[str]]:
        """Partition ``feature_dfs`` into (qualifying, dropped) instrument ids.

        The threshold is absolute: an instrument either has that many real
        days of coverage in the window or it does not. It is never relaxed
        to match whatever coverage happens to be present in this call, so a
        universe of uniformly short-history instruments is fully dropped
        (and the caller's floor check then fails loudly) rather than
        silently training on statistically thin data.

        Never raises. Logs a ``logger.warning`` per dropped instrument. A universe instrument with
        no feature frame at all (no source covers it) is dropped too (SO-13), not a run-level error.
        """
        t = self._t
        training_start_dt = pd.Timestamp(t._training_start, tz="UTC")
        training_end_dt = pd.Timestamp(t._training_end, tz="UTC")

        qualifying: List[str] = []
        dropped: List[str] = []
        # SO-13: an instrument whose frame lacks a selected feature column (e.g. bars but no
        # alpha-pool signal) is left out of the matrix by prealign_feature_tensor; drop it HERE so
        # it is counted, logged and recorded, and never scored on partial features.
        required_columns = set(self.get_feature_names())
        for inst, df in feature_dfs.items():
            missing_columns = required_columns - set(df.columns)
            if missing_columns:
                dropped.append(inst)
                logger.warning(
                    "ml_training_instrument_dropped_missing_features",
                    extra={
                        "instrument_id": inst,
                        "missing_column_count": len(missing_columns),
                        "reason": "frame lacks selected feature columns",
                    },
                )
                continue
            idx_in_window = df.index[
                (df.index >= training_start_dt) & (df.index <= training_end_dt)
            ]
            if t._universe_membership is not None:
                has_member_bars = bool(
                    self._instrument_member_mask(inst, idx_in_window, t._universe_membership).any()
                )
                if has_member_bars:
                    qualifying.append(inst)
                else:
                    dropped.append(inst)
                    logger.warning(
                        "ml_training_instrument_dropped_no_member_coverage",
                        extra={
                            "instrument_id": inst,
                            "training_start": t._training_start,
                            "training_end": t._training_end,
                        },
                    )
                continue
            coverage_days = (
                int((idx_in_window.max() - idx_in_window.min()).days)
                if len(idx_in_window) > 0
                else 0
            )

            if coverage_days >= MIN_TRAINING_WINDOW_COVERAGE_DAYS:
                qualifying.append(inst)
            else:
                dropped.append(inst)
                logger.warning(
                    "ml_training_instrument_dropped_insufficient_coverage",
                    extra={
                        "instrument_id": inst,
                        "coverage_days": coverage_days,
                        "min_required_days": MIN_TRAINING_WINDOW_COVERAGE_DAYS,
                        "training_start": t._training_start,
                        "training_end": t._training_end,
                    },
                )

        for inst in t._instruments:
            if inst not in feature_dfs:
                dropped.append(inst)
                logger.warning(
                    "ml_training_instrument_dropped_no_features",
                    extra={
                        "instrument_id": inst,
                        "reason": "no feature columns from the selected sources",
                    },
                )

        return sorted(qualifying), sorted(dropped)

    def require_min_qualifying_instruments(self, qualifying: List[str], dropped: List[str]) -> None:
        """Raise ``InsufficientDataError`` when fewer than ``MIN_TRAINING_INSTRUMENTS`` qualify.

        The floor is absolute, never relaxed to the configured universe size: a universe
        smaller than it, or reduced below it by coverage drops, is refused.
        """

        total = len(qualifying) + len(dropped)

        if len(qualifying) < MIN_TRAINING_INSTRUMENTS:
            raise InsufficientDataError(
                f"Only {len(qualifying)} instrument(s) have sufficient training-window "
                f"coverage (minimum required: {MIN_TRAINING_INSTRUMENTS} of {total} "
                f"configured); {len(dropped)} instrument(s) dropped: {dropped}."
            )

        if dropped:
            logger.info(
                "ml_training_partial_coverage_summary",
                extra={
                    "qualifying_instruments": qualifying,
                    "dropped_instruments": dropped,
                },
            )

    def build_training_matrix(
        self,
        feature_dfs: Dict[str, pd.DataFrame],
        close_prices: Dict[str, pd.Series],
        fold_timestamps: pd.DatetimeIndex,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Build (X, y) training matrix for one fold."""
        x, y, _, _ = self.build_training_matrix_with_metadata(
            feature_dfs, close_prices, fold_timestamps
        )
        return x, y

    def load_target_dfs(self) -> Dict[str, pd.DataFrame]:
        """Load target DataFrames for all instruments.

        When a user label calculator is present, targets are
        computed in-memory per-run via ``MLTrainer._compute_user_targets`` —
        never read from TargetStore. Otherwise falls back to the disk-backed
        TargetStore for the configured ``target_spec``.
        """

        t = self._t
        if t._user_label_source is not None:
            return t._compute_user_targets()

        target_dfs: Dict[str, pd.DataFrame] = {}
        spec = t._target_spec
        if spec is None:
            raise RuntimeError("no target_spec is configured, so TargetStore has no key")
        spec_hash = spec.version_hash
        missing = []
        for inst in t._instruments:
            if t._target_store.exists(spec_hash, inst):
                target_dfs[inst] = t._target_store.load(spec_hash, inst)
            else:
                missing.append(inst)
        if missing and len(target_dfs) < MIN_TRAINING_INSTRUMENTS:
            raise InsufficientDataError(
                f"TargetStore: only {len(target_dfs)} of {len(t._instruments)} instrument(s) "
                f"have a target for spec_hash '{spec_hash}' (minimum {MIN_TRAINING_INSTRUMENTS}); "
                f"missing {missing}. Run `ml labels` with matching target_spec first."
            )
        if missing:
            # The labels phase drops an instrument it cannot label (count + reason printed
            # there); training goes on with the rest and its label tensor leaves those rows out.
            logger.warning(
                "ml_train_instruments_without_targets",
                extra={
                    "missing_count": len(missing),
                    "missing": missing,
                    "total": len(t._instruments),
                    "spec_hash": spec_hash,
                },
            )
        return target_dfs

    def build_training_matrix_with_metadata(
        self,
        feature_dfs: Dict[str, pd.DataFrame],
        close_prices: Dict[str, pd.Series],
        fold_timestamps: pd.DatetimeIndex,
    ) -> Tuple[np.ndarray, np.ndarray, List[pd.Timestamp], List[str]]:
        """Build (X, y, row_timestamps, row_instruments) for a training fold."""
        return self.build_training_matrix_families(feature_dfs, close_prices, fold_timestamps)

    def build_training_matrix_families(
        self,
        feature_dfs: Dict[str, pd.DataFrame],
        close_prices: Dict[str, pd.Series],
        fold_timestamps: pd.DatetimeIndex,
    ) -> Tuple[np.ndarray, np.ndarray, List[pd.Timestamp], List[str]]:
        """Build training matrix for family-based specs (V3/V4+).

        Row order is timestamp-major, instrument-minor.
        """
        t = self._t
        feature_names = self.get_feature_names()
        n_feature_names = len(feature_names)
        is_price_flips = t._label_type == "price_flips"

        # No runtime cross-sectional FILL. That step existed to
        # reconstruct the `cross_sectional` family's columns, which were cached
        # as NaN and derived from peers at training time. Both ML feature sources
        # are plain per-instrument series carrying their own values, so there is
        # nothing to fill. Cross-sectional rank NORMALIZATION (step 3b below) is
        # a different, config-driven step and is unaffected.

        usable_end = len(fold_timestamps) - self.in_sample_label_drop()
        if usable_end <= 0:
            return (
                np.empty((0, n_feature_names)),
                np.empty((0,)),
                [],
                [],
            )
        usable_timestamps = fold_timestamps[:usable_end]

        target_dfs: Optional[Dict[str, pd.DataFrame]] = None
        if t._use_target_spec:
            target_dfs = self.load_target_dfs()

        # 1) Pre-align features into a (n_ts, n_inst, n_features) tensor
        f, present_mask, instruments_present = self.prealign_feature_tensor(
            feature_dfs, feature_names, usable_timestamps
        )
        if f.size == 0 or len(instruments_present) == 0:
            return (
                np.empty((0, n_feature_names)),
                np.empty((0,)),
                [],
                [],
            )

        # 2) Row-level feature-validity mask: PIT membership (if active) + finite features.
        # Non-member cells are excluded BEFORE cross-sectional ranking so they cannot
        # influence peer ranks or enter training/validation rows.
        if t._universe_membership is not None:
            present_mask = present_mask & self._membership_mask(
                instruments_present, usable_timestamps, t._universe_membership
            )
        any_finite = np.any(np.isfinite(f), axis=2)
        feat_ok = present_mask & any_finite

        # 3) Cross-sectional rank normalization of all features (in-place on F)
        if t._cs_rank_normalize_features and len(instruments_present) >= 2:
            self.cs_rank_normalize_tensor(f, feat_ok, t._feature_rank_ties)

        # 4) Build label tensor
        labels, label_ok, future_closes_per_cell = self.build_labels_tensor(
            close_prices, target_dfs, instruments_present, usable_timestamps
        )

        # 5) Combined row-survival mask (timestamp-major, inst-minor via np.nonzero)
        row_mask = np.ascontiguousarray(feat_ok & label_ok)
        ts_idx_arr, inst_idx_arr = np.nonzero(row_mask)
        if ts_idx_arr.size == 0:
            return (
                np.empty((0, n_feature_names)),
                np.empty((0,)),
                [],
                [],
            )

        x_raw = f[ts_idx_arr, inst_idx_arr, :]
        y_raw = labels[ts_idx_arr, inst_idx_arr]
        row_ts: List[pd.Timestamp] = [usable_timestamps[i] for i in ts_idx_arr]
        row_inst: List[str] = [instruments_present[i] for i in inst_idx_arr]

        x_clean = np.where(np.isfinite(x_raw), x_raw, 0.0)

        if is_price_flips and future_closes_per_cell is not None:
            future_closes_matrix: Optional[np.ndarray] = future_closes_per_cell[
                ts_idx_arr, inst_idx_arr, :
            ]
        else:
            future_closes_matrix = None

        if t._use_target_spec:
            y = y_raw
        else:
            y = t._transform_labels(
                y_raw, row_ts, future_closes=future_closes_matrix, row_inst=row_inst
            )
        return x_clean, y, row_ts, row_inst

    def prealign_feature_tensor(
        self,
        feature_dfs: Dict[str, pd.DataFrame],
        feature_names: List[str],
        usable_timestamps: pd.DatetimeIndex,
    ) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """Reindex each instrument's feature DataFrame onto ``usable_timestamps``
        and stack into a (n_ts, n_inst, n_features) float64 tensor.
        """
        t = self._t
        n_ts = len(usable_timestamps)
        n_features = len(feature_names)

        instruments_present: List[str] = []
        aligned_blocks: List[np.ndarray] = []
        present_cols: List[np.ndarray] = []
        for inst in t._instruments:
            if inst not in feature_dfs:
                continue
            df = feature_dfs[inst]
            missing_cols = [c for c in feature_names if c not in df.columns]
            if missing_cols:
                continue
            aligned = df[feature_names].reindex(usable_timestamps)
            aligned_blocks.append(aligned.to_numpy(dtype=np.float64, copy=False))
            present_cols.append(df.index.get_indexer(usable_timestamps) >= 0)
            instruments_present.append(inst)

        n_inst = len(instruments_present)
        if n_inst == 0:
            return (
                np.empty((n_ts, 0, n_features), dtype=np.float64),
                np.empty((n_ts, 0), dtype=bool),
                [],
            )

        f = np.empty((n_ts, n_inst, n_features), dtype=np.float64)
        present_mask = np.empty((n_ts, n_inst), dtype=bool)
        for j in range(n_inst):
            f[:, j, :] = aligned_blocks[j]
            present_mask[:, j] = present_cols[j]
        return f, present_mask, instruments_present

    @staticmethod
    def cs_rank_normalize_tensor(
        tensor: np.ndarray,
        feat_ok: np.ndarray,
        ties: FeatureRankTies,
    ) -> None:
        """Rank-normalize each feature cross-sectionally (in-place on tensor)."""
        n_ts, n_inst, n_feat = tensor.shape
        if n_inst < 2:
            return
        for f in range(n_feat):
            col = tensor[:, :, f]
            masked = np.where(feat_ok, col, np.nan)
            finite = np.isfinite(masked)
            n_valid = finite.sum(axis=1)
            for t in range(n_ts):
                nv = n_valid[t]
                if nv < 2:
                    continue
                valid_mask = finite[t]
                vals = masked[t, valid_mask]
                if ties is FeatureRankTies.AVERAGE:
                    ranks = average_ranks(vals)
                else:
                    ranks = vals.argsort().argsort() + 1.0
                col[t, valid_mask] = ranks / nv

    @staticmethod
    def medmad_clip_series(
        values_full: np.ndarray, clip_factor: float, roll_cap: int
    ) -> np.ndarray:
        """Return one feature series with MedMAD outliers clipped (input untouched).

        Each finite value is clipped to ``median +/- clip_factor * 1.4826 * MAD``
        of the ``roll_cap`` finite values BEFORE it (raw, not already-clipped),
        or of all prior finite values while fewer than ``roll_cap`` exist. The
        clip of the last value therefore depends only on the trailing
        ``roll_cap + 1`` finite values, which is what lets inference replay it.
        """
        from numpy.lib.stride_tricks import sliding_window_view

        _consistency = 1.4826

        valid = np.isfinite(values_full)
        valid_idx = np.where(valid)[0]
        n = len(valid_idx)
        if n < 3:
            return values_full.copy()

        values = values_full[valid_idx]
        clipped = values.copy()

        # Early portion: expanding window (loop bounded by roll_cap)
        for k in range(2, min(roll_cap, n)):
            window = values[:k]
            med = np.median(window)
            mad = np.median(np.abs(window - med))
            smad = _consistency * mad
            if smad < 1e-12:
                continue
            lo = med - clip_factor * smad
            hi = med + clip_factor * smad
            if clipped[k] < lo:
                clipped[k] = lo
            elif clipped[k] > hi:
                clipped[k] = hi

        # Late portion: rolling window (vectorized)
        if n > roll_cap:
            pw = sliding_window_view(values, roll_cap)[: n - roll_cap]
            meds = np.median(pw, axis=1)
            mads = np.median(np.abs(pw - meds[:, None]), axis=1)
            smads = _consistency * mads
            vals_k = values[roll_cap:]
            lo = meds - clip_factor * smads
            hi = meds + clip_factor * smads
            valid_mad = smads > 1e-12
            mask_lo = valid_mad & (vals_k < lo)
            mask_hi = valid_mad & (vals_k > hi)
            clipped[roll_cap:][mask_lo] = lo[mask_lo]
            clipped[roll_cap:][mask_hi] = hi[mask_hi]

        result = values_full.copy()
        result[valid_idx] = clipped
        return result

    def apply_medmad_globally(
        self,
        feature_dfs: Dict[str, "pd.DataFrame"],
        clip_factor: float = 3.0,
        roll_cap: int = MEDMAD_ROLL_CAP,
    ) -> None:
        """Apply MedMAD outlier clipping to all feature DataFrames in one pass.

        Uses a rolling window of size roll_cap (prior-only) for O(N*n) per column.
        Early timestamps (k < roll_cap) fall back to the expanding window.
        Columns are processed in parallel using a ThreadPoolExecutor.
        """

        def _process_task(task: Tuple[str, str]) -> Tuple[str, str, np.ndarray]:
            inst, col = task
            series = feature_dfs[inst][col].to_numpy(dtype=np.float64)
            return inst, col, self.medmad_clip_series(series, clip_factor, roll_cap)

        all_tasks: List[Tuple[str, str]] = [
            (inst, col) for inst, df in feature_dfs.items() for col in df.columns
        ]

        n_workers = min(4, max(1, len(all_tasks)))
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            results = list(pool.map(_process_task, all_tasks))

        for inst, col, clipped_vals in results:
            feature_dfs[inst].loc[:, col] = clipped_vals

    @staticmethod
    def medmad_clip_tensor(
        tensor: np.ndarray,
        feat_ok: np.ndarray,
        clip_factor: float = 3.0,
    ) -> None:
        """Clip per-instrument, per-feature time-series outliers using expanding-window MedMAD
        (in-place)."""
        _consistency = 1.4826
        n_ts, n_inst, n_feat = tensor.shape

        for j in range(n_inst):
            for f in range(n_feat):
                col = tensor[:, j, f]
                ok = feat_ok[:, j]
                valid = ok & np.isfinite(col)
                valid_indices = np.where(valid)[0]
                if len(valid_indices) < 3:
                    continue

                values = col[valid_indices]
                n_valid = len(values)
                cummed = np.empty(n_valid)
                cummad = np.empty(n_valid)
                for k in range(n_valid):
                    if k == 0:
                        cummed[k] = values[0]
                        cummad[k] = 0.0
                        continue
                    window = values[:k]
                    med = np.median(window)
                    cummed[k] = med
                    cummad[k] = np.median(np.abs(window - med))

                scaled_mad = _consistency * cummad
                lower = cummed - clip_factor * scaled_mad
                upper = cummed + clip_factor * scaled_mad

                for k, t in enumerate(valid_indices):
                    if scaled_mad[k] < 1e-12:
                        continue
                    if col[t] < lower[k]:
                        col[t] = lower[k]
                    elif col[t] > upper[k]:
                        col[t] = upper[k]

    def build_labels_tensor(
        self,
        close_prices: Dict[str, pd.Series],
        target_dfs: Optional[Dict[str, pd.DataFrame]],
        instruments_present: List[str],
        usable_timestamps: pd.DatetimeIndex,
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
        """Compute a (n_ts, n_inst) label tensor, a validity mask, and an
        optional per-cell future-closes tensor for the price_flips path.
        """
        t = self._t
        if t._use_target_spec and target_dfs is not None:
            y, label_ok = self._target_spec_labels(
                target_dfs, instruments_present, usable_timestamps
            )
            return y, label_ok, None
        if t._label_type == "price_flips":
            return self._price_flip_labels(close_prices, instruments_present, usable_timestamps)
        y, label_ok = self._forward_return_labels(
            close_prices, instruments_present, usable_timestamps
        )
        return y, label_ok, None

    @staticmethod
    def _target_spec_labels(
        target_dfs: Dict[str, pd.DataFrame],
        instruments_present: List[str],
        usable_timestamps: pd.DatetimeIndex,
    ) -> Tuple[np.ndarray, np.ndarray]:
        shape = (len(usable_timestamps), len(instruments_present))
        y = np.full(shape, np.nan, dtype=np.float64)
        label_ok = np.zeros(shape, dtype=bool)
        for j, inst in enumerate(instruments_present):
            if inst not in target_dfs:
                continue
            tdf = target_dfs[inst]
            if "target" not in tdf.columns or "valid" not in tdf.columns:
                continue
            aligned = tdf[["target", "valid"]].reindex(usable_timestamps)
            target_arr = aligned["target"].to_numpy(dtype=np.float64, copy=False)
            valid_arr = aligned["valid"].fillna(False).to_numpy()
            valid_bool = np.asarray(valid_arr, dtype=bool)
            y[:, j] = target_arr
            label_ok[:, j] = valid_bool & np.isfinite(target_arr)
        return y, label_ok

    def _price_flip_labels(
        self,
        close_prices: Dict[str, pd.Series],
        instruments_present: List[str],
        usable_timestamps: pd.DatetimeIndex,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        h = self._t._label_horizon
        shape = (len(usable_timestamps), len(instruments_present))
        y = np.full(shape, np.nan, dtype=np.float64)
        label_ok = np.zeros(shape, dtype=bool)
        future_closes_per_cell = np.zeros((*shape, h), dtype=np.float64)
        for j, inst in enumerate(instruments_present):
            if inst not in close_prices:
                continue
            close_series = close_prices[inst]
            close_arr = close_series.to_numpy(dtype=np.float64, copy=False)
            n_close = close_arr.shape[0]
            idx_arr = close_series.index.get_indexer(usable_timestamps)
            has_ts = idx_arr >= 0
            has_window = has_ts & (idx_arr + h <= n_close)
            # Safe indexing: only evaluate where has_window
            safe_idx = np.where(has_ts, idx_arr, 0)
            close_t = np.where(has_ts, close_arr[safe_idx], 0.0)
            positive_close = has_ts & (close_t > 0)
            ok = has_window & positive_close
            label_ok[:, j] = ok
            y[:, j] = np.where(ok, 0.0, np.nan)
            # Populate future_closes_per_cell for valid rows.
            if ok.any() and n_close >= h:
                from numpy.lib.stride_tricks import sliding_window_view

                windows = sliding_window_view(close_arr, h)  # (L - H + 1, H)
                # For rows where ok: copy windows[idx_arr[row]]
                valid_rows = np.nonzero(ok)[0]
                future_closes_per_cell[valid_rows, j, :] = windows[idx_arr[valid_rows]]
        return y, label_ok, future_closes_per_cell

    def _forward_return_labels(
        self,
        close_prices: Dict[str, pd.Series],
        instruments_present: List[str],
        usable_timestamps: pd.DatetimeIndex,
    ) -> Tuple[np.ndarray, np.ndarray]:
        t = self._t
        shape = (len(usable_timestamps), len(instruments_present))
        y = np.full(shape, np.nan, dtype=np.float64)
        label_ok = np.zeros(shape, dtype=bool)
        # H counts bars: shift by H bar periods, not H hours.
        try:
            bar_delta = FREQUENCY_DELTAS[Frequency(t._bar_frequency)]
        except (KeyError, ValueError) as exc:
            raise ValueError(
                f"unsupported bar_frequency {t._bar_frequency!r} for label horizon"
            ) from exc
        label_ts = usable_timestamps + t._label_horizon * pd.Timedelta(bar_delta)
        for j, inst in enumerate(instruments_present):
            if inst not in close_prices:
                continue
            close_series = close_prices[inst]
            close_t = close_series.reindex(usable_timestamps).to_numpy(dtype=np.float64, copy=False)
            close_th = close_series.reindex(label_ts).to_numpy(dtype=np.float64, copy=False)
            row_ok = np.isfinite(close_t) & np.isfinite(close_th) & (close_t > 0)
            label_ok[:, j] = row_ok
            with np.errstate(invalid="ignore", divide="ignore"):
                y[:, j] = np.where(row_ok, (close_th - close_t) / close_t, np.nan)
        return y, label_ok

    def residualize_cs_rank(
        self,
        y_raw: np.ndarray,
        ts_ns: np.ndarray,
        row_inst: Optional[List[str]],
    ) -> np.ndarray:
        """Residualize forward returns against BTC beta, then cross-sectional rank."""

        def _plain_cs_rank() -> np.ndarray:
            y_series = pd.Series(y_raw, dtype=np.float64)
            return y_series.groupby(ts_ns).rank(pct=True).to_numpy(dtype=np.float64)

        if row_inst is None:
            return _plain_cs_rank()

        btc_inst = "okx_perp:BTC-USDT-SWAP"

        unique_ts, ts_inv = np.unique(ts_ns, return_inverse=True)
        unique_inst: List[str] = list(dict.fromkeys(row_inst))
        inst_to_j: Dict[str, int] = {inst: j for j, inst in enumerate(unique_inst)}
        n_ts, n_inst = len(unique_ts), len(unique_inst)

        if btc_inst not in inst_to_j:
            return _plain_cs_rank()

        # Vectorized pivot: flat (row) → 2D (n_ts, n_inst)
        inst_idx = np.array([inst_to_j[inst] for inst in row_inst], dtype=np.intp)
        y = np.full((n_ts, n_inst), np.nan, dtype=np.float64)
        y[ts_inv, inst_idx] = y_raw

        btc_j = inst_to_j[btc_inst]
        btc_returns = y[:, btc_j]

        btc_finite = np.isfinite(btc_returns)
        if btc_finite.sum() < 5:
            return _plain_cs_rank()

        betas = np.ones(n_inst, dtype=np.float64)
        for j in range(n_inst):
            inst_rets = y[:, j]
            joint = btc_finite & np.isfinite(inst_rets)
            if joint.sum() < 5:
                continue
            # Use same sample and ddof=0 for cov and var to avoid bias
            btc_sub = btc_returns[joint]
            btc_var_j = np.var(btc_sub)
            if btc_var_j < 1e-10:
                continue
            betas[j] = np.cov(inst_rets[joint], btc_sub, ddof=0)[0, 1] / btc_var_j

        # Vectorized residual subtraction
        btc_ret_per_row = btc_returns[ts_inv]
        finite_mask = np.isfinite(btc_ret_per_row)
        residuals = y_raw.copy()
        residuals[finite_mask] -= betas[inst_idx][finite_mask] * btc_ret_per_row[finite_mask]

        res_series = pd.Series(residuals, dtype=np.float64)
        return res_series.groupby(ts_ns).rank(pct=True).to_numpy(dtype=np.float64)
