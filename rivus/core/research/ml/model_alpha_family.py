"""``MLModelAlphaFamily``: a trained ML model as a pipeline alpha family.

Inference reads the MODEL's metadata (``feature_set``, ``alpha_signal_ids``, ``lookbacks``),
never worldview config, which may have drifted since training. Metadata is required; a model
missing it raises.

Alpha-pool columns come from the signal store (not the field store):
``signals/<worldview>/<alpha_id>`` via ``get_signal_storage_backend``, keyed by the MODEL's
worldview only (the worldview is the tenancy boundary). A bar reads the row keyed by the last
COMPLETED bar's start, as the trainer joined it.
"""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING, Optional, TypeVar

import numpy as np
import pandas as pd

from rivus.core.infra.storage.alpha_identity import (
    OwnerSegment,
    alpha_feature_name,
    safe_alpha_component,
)
from rivus.core.market_data.bars.bar_builder import FREQUENCY_DELTAS
from rivus.core.market_data.fields.errors import FieldCoverageError, UnknownFieldError
from rivus.core.market_data.trading_calendar import MarketCalendar
from rivus.core.research.analysis.signal_store import (
    get_signal_storage_backend,
    signal_artifact_key,
)
from rivus.core.research.features.alpha.pool_feature_loader import (
    AlphaPoolFeatureLoader,
    AlphaPoolSource,
)
from rivus.core.research.ml.constant import (
    MEDMAD_ROLL_CAP,
    MODEL_METADATA_FIELD_DROPPED_INSTRUMENTS,
    MODEL_METADATA_FIELD_LABEL_HORIZON_BARS,
    MODEL_METADATA_FIELD_PER_DATE_MEMBERSHIP,
    RAW_OHLCV_FEATURE_NAMES,
)
from rivus.core.research.ml.feature.builder import FeatureBuilder
from rivus.core.research.ml.feature.types import (
    FEATURE_RANK_TIES_FIELD,
    FeatureRankTies,
    trained_rank_ties,
)
from rivus.core.research.ml.preprocessing import apply_saved_feature_transform
from rivus.core.research.ml.training_kinds import FeatureNormalizationKind, FeatureSourceKind
from rivus.core.research.ml.variant_cadence import require_rebalance_at_label_horizon

if TYPE_CHECKING:  # pragma: no cover — typing only
    from rivus.core.market_data.fields.data_context import DataContext
    from rivus.core.research.ml.model_store import ModelStore
    from rivus.core.research.ml.models.protocol import PredictionModel

_MetaT = TypeVar("_MetaT")

_DAY_NS = pd.Timedelta(days=1).value


class MLFeatureUnavailableError(RuntimeError):
    """A declared model feature cannot be served at inference.

    Raised instead of zero-filling, which drops every instrument and reports a clean
    zero-trade backtest that reads as a model verdict.
    """

    def __init__(self, *, model_version: str, feature: str, reason: str) -> None:
        self.model_version = model_version
        self.feature = feature
        self.reason = reason
        super().__init__(
            f"Model {model_version!r} feature {feature!r} cannot be served at inference: "
            f"{reason}. Refusing to zero-fill a column the model was fit on."
        )


class MlModelMetadataInvalidError(ValueError):
    """The model metadata does not carry a boolean ``cs_rank_normalize_features``.

    Stored model-artifact data, not a caller bug. It stays a ``ValueError``, as the raise it
    replaces.
    """


# The single feature name this family emits. CrossSectionalStrategy selects one
# named feature out of the family panel, so the name is contractual between the
# family and whoever constructs the strategy — hence a constant, not a literal
# repeated at both ends.
ML_SCORE_FEATURE_NAME = "ml_score"


def ml_alpha_signal_ids(metadata: dict, model_version: str) -> dict[str, str]:
    """``{feature_name: alpha_id}`` for a model's alpha-pool columns, in the model's worldview.

    Derived from the stored ``feature_names`` (the trainer's ground truth, which
    also covers ``alpha_signal_ids: []`` = "every accepted signal"), not from the
    ids list. Every non-OHLCV column must be ``alpha_<model worldview>__<id>``;
    one naming any other worldview is refused — reading it would read another
    tenant's scores.
    """
    if FeatureSourceKind.ALPHA_POOL.value not in (metadata.get("feature_set") or []):
        return {}
    worldview_id = metadata.get("worldview_id")
    if not worldview_id:
        raise MLFeatureUnavailableError(
            model_version=model_version,
            feature="alpha_pool",
            reason="model metadata carries no 'worldview_id' to scope its signal reads to",
        )
    # The round trip below, not this prefix, is the check: it fails if the
    # naming convention in alpha_feature_name ever moves away from this split.
    prefix = f"alpha_{safe_alpha_component(worldview_id)}__"
    columns: dict[str, str] = {}
    for name in metadata.get("feature_names") or []:
        if name in RAW_OHLCV_FEATURE_NAMES:
            continue
        alpha_id = name[len(prefix) :] if name.startswith(prefix) else ""
        if not alpha_id or alpha_feature_name(worldview_id, alpha_id) != name:
            raise MLFeatureUnavailableError(
                model_version=model_version,
                feature=name,
                reason=(
                    f"not an alpha-pool signal of the model's worldview {worldview_id!r}; "
                    "only that worldview's signals may be read"
                ),
            )
        columns[name] = alpha_id
    return columns


def ml_alpha_signal_keys(
    metadata: dict, model_version: str, *, owner: "OwnerSegment"
) -> tuple[str, ...]:
    """The signal parquet keys a model's inference reads — the parent staging input."""
    worldview_id = str(metadata.get("worldview_id") or "")
    return tuple(
        signal_artifact_key(owner=owner, worldview_id=worldview_id, alpha_id=alpha_id)
        for alpha_id in ml_alpha_signal_ids(metadata, model_version).values()
    )


class MLModelAlphaFamily:
    """Score every universe instrument with a trained model (``AlphaFamilyLike``).

    ``compute(ctx)`` returns ``{instrument_id: {"ml_score": float}}`` over the
    full universe — the timestamp × instrument panel inference requires, not just
    the instruments a portfolio step would retain.
    ``model_store`` is user/worldview scoped: guessing the scope is how one tenant reads another's
    model. A paper/live engine does not check cadence for a model with no recorded horizon.

    Submitted strategies import it from ``rivus_sdk``, take ``model_store`` and
    ``model_version`` in their constructor (the engine injects ``model_store``) and declare
    their own warmup: ``MEDMAD_ROLL_CAP + 1`` (51) bars for a MedMAD-clipped model.
    """

    def __init__(
        self,
        model_version: str,
        instruments: list[str],
        model_store: ModelStore,
        *,
        rebalance_bars: int,
    ) -> None:
        if not model_version:
            raise ValueError("model_version must be non-empty")
        if not instruments:
            raise ValueError("instruments must be non-empty")
        if model_store is None:
            raise ValueError(
                "model_store is required — it is user/worldview scoped and must not "
                "be constructed implicitly."
            )
        self._model_version = model_version
        self._instruments = list(dict.fromkeys(instruments))
        self._model_store = model_store
        self._rebalance_bars = rebalance_bars
        self._model: Optional[PredictionModel] = None
        self._feature_names: list[str] = []
        self._feature_set: frozenset[FeatureSourceKind] = frozenset()
        self._alpha_signal_ids: Optional[list[str]] = None
        self._metadata: dict = {}
        self._scored_universe: list[str] = []
        self._per_date_membership: bool = False
        self._cs_rank_normalize_features = False
        self._feature_rank_ties = FeatureRankTies.AVERAGE
        self._feature_normalization = FeatureNormalizationKind.NONE
        self._feature_normalization_clip = 0.0
        # feature name -> alpha_id, and {instrument: frame of those columns}.
        self._alpha_columns: dict[str, str] = {}
        # (instrument, feature name) -> (UTC ns stamps, values), finite rows only.
        self._alpha_series: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
        self._grid_window_key: Optional[tuple[int, int, MarketCalendar]] = None
        self._grid_window = np.empty(0, dtype=np.int64)
        # feature name -> (first, newest) stored score across instruments.
        self._alpha_extents: dict[str, tuple["pd.Timestamp", "pd.Timestamp"]] = {}

    def _ensure_loaded(self) -> PredictionModel:
        """Load the model once and resolve the feature contract it was fit on."""
        if self._model is not None:
            return self._model
        model, metadata = self._model_store.load(self._model_version)

        names = self._resolve_feature_names(metadata)
        self._load_normalization(metadata)
        self._resolve_scored_universe(metadata)
        horizon = metadata.get(MODEL_METADATA_FIELD_LABEL_HORIZON_BARS)
        if horizon is not None:
            require_rebalance_at_label_horizon(
                rebalance_bars=self._rebalance_bars,
                label_horizon_bars=int(horizon),
                horizon_source="recorded in the model's metadata",
                model_version=self._model_version,
                variant=None,
            )
        self._alpha_columns = ml_alpha_signal_ids(metadata, self._model_version)
        if self._alpha_columns:
            self._load_alpha_series(str(metadata["worldview_id"]))
        self._feature_names = names
        self._model = model
        self._metadata = metadata
        return model

    def _resolve_feature_names(self, metadata: dict) -> list[str]:
        """Feature sources and the exact column order the model was fit on."""
        raw_feature_set = metadata.get("feature_set")
        if not raw_feature_set:
            raise ValueError(
                f"Model {self._model_version!r} carries no 'feature_set' metadata. "
                "Inference must reproduce the exact feature sourcing the "
                "model was trained on; models without that metadata were discarded, not "
                "migrated, so retrain rather than guessing a default."
            )
        self._feature_set = frozenset(FeatureSourceKind(kind) for kind in raw_feature_set)
        self._alpha_signal_ids = metadata.get("alpha_signal_ids")
        if FeatureSourceKind.ALPHA_POOL in self._feature_set and self._alpha_signal_ids is None:
            raise ValueError(
                f"Model {self._model_version!r} selects 'alpha_pool' but carries no "
                "'alpha_signal_ids' metadata."
            )

        # Column ORDER is contractual: the model was fit on this exact ordering,
        # so it is rebuilt the same way here rather than re-derived from whatever
        # order a loader happens to return today.
        names: list[str] = []
        if FeatureSourceKind.RAW_OHLCV in self._feature_set:
            names.extend(RAW_OHLCV_FEATURE_NAMES)
        if FeatureSourceKind.ALPHA_POOL in self._feature_set:
            names.extend(self._alpha_signal_ids or [])
        stored_names = metadata.get("feature_names")
        if stored_names:
            # The trainer's own recorded ordering wins when present — it is the
            # ground truth for what the matrix looked like at fit time.
            names = list(stored_names)
        if not names:
            raise ValueError(
                f"Model {self._model_version!r} resolves to an empty feature column "
                "list; it cannot be scored."
            )
        return names

    def _load_normalization(self, metadata: dict) -> None:
        """Cross-sectional ranking flag and MedMAD clip the model was fit with."""
        # The trainer ranks every feature across the universe per timestamp
        # before fitting (FeatureBuilder.cs_rank_normalize_tensor), so the model
        # only ever saw ranks in (0, 1]. Required, not defaulted: guessing
        # "no ranking" feeds raw prices to a model fit on ranks.
        cs_rank = metadata.get("cs_rank_normalize_features")
        if not isinstance(cs_rank, bool):
            raise MlModelMetadataInvalidError(
                f"Model {self._model_version!r} carries no boolean "
                "'cs_rank_normalize_features' metadata; inference cannot tell whether "
                "the model was fit on cross-sectional ranks or raw values."
            )
        self._cs_rank_normalize_features = cs_rank
        self._feature_rank_ties = trained_rank_ties(metadata.get(FEATURE_RANK_TIES_FIELD))
        # The trainer MedMAD-clips each instrument's feature series before
        # ranking (MLTrainer._train_single_head); inference replays the clip.
        self._feature_normalization = FeatureNormalizationKind(
            self._required_metadata(metadata, "feature_normalization")
        )
        if self._feature_normalization is FeatureNormalizationKind.MEDMAD:
            self._feature_normalization_clip = float(
                self._required_metadata(metadata, "feature_normalization_clip")
            )

    def _resolve_scored_universe(self, metadata: dict) -> None:
        # The cross-section the model was fit on: the configured universe, in
        # the trainer's order, minus instruments
        # the trainer dropped for coverage. Scoring any other set would rank each
        # instrument against different peers than the model ever saw.
        # Under per-date index membership, constituent unions shift across
        # train/OOS windows; inference scores only ``ctx.universe.active()`` (each
        # bar's PIT members), so the run universe may legitimately differ from
        # the training union.
        trained = list(self._required_metadata(metadata, "instruments"))
        dropped = set(self._required_metadata(metadata, MODEL_METADATA_FIELD_DROPPED_INSTRUMENTS))
        self._per_date_membership = bool(metadata.get(MODEL_METADATA_FIELD_PER_DATE_MEMBERSHIP))
        if self._per_date_membership:
            self._scored_universe = [inst for inst in self._instruments if inst not in dropped]
            return
        if set(self._instruments) != set(trained):
            raise ValueError(
                f"Model {self._model_version!r} was trained on instruments "
                f"{sorted(trained)!r} but is asked to score {sorted(self._instruments)!r}; "
                "a cross-sectional model must score the universe it was fit on."
            )
        self._scored_universe = [inst for inst in trained if inst not in dropped]

    def _load_alpha_series(self, worldview_id: str) -> None:
        """Load each alpha column's stored scores per instrument and their extents."""
        owner = OwnerSegment.from_user_id(self._model_store.user_id)
        frames = AlphaPoolFeatureLoader(
            AlphaPoolSource(
                entries=[
                    {
                        "alpha_id": alpha_id,
                        "worldview_id": worldview_id,
                        "signal_store_path": signal_artifact_key(
                            owner=owner, worldview_id=worldview_id, alpha_id=alpha_id
                        ),
                    }
                    for alpha_id in self._alpha_columns.values()
                ]
            ),
            backend=get_signal_storage_backend(),
            owner=owner,
        ).load_per_instrument()
        # Read once per bar per instrument per column: held as sorted int64
        # stamps + values (finite rows only) so a lookup is a searchsorted,
        # not a mask over the whole history.
        for instrument_id, frame in frames.items():
            for name in self._alpha_columns:
                column = frame[name].dropna().sort_index()
                if column.empty:
                    continue
                self._alpha_series[(instrument_id, name)] = (
                    # asi8 is in the index's own unit; parquet can carry us.
                    column.index.as_unit("ns").asi8,
                    column.to_numpy(dtype=np.float64),
                )
        for name in self._alpha_columns:
            stamps = [s for (_, n), (s, _) in self._alpha_series.items() if n == name]
            if stamps:
                self._alpha_extents[name] = (
                    pd.Timestamp(min(s[0] for s in stamps), tz="UTC"),
                    pd.Timestamp(max(s[-1] for s in stamps), tz="UTC"),
                )

    def _required_metadata(self, metadata: dict[str, _MetaT], key: str) -> _MetaT:
        if key not in metadata:
            raise ValueError(
                f"Model {self._model_version!r} carries no {key!r} metadata; inference "
                "cannot rebuild the feature matrix it was trained on. Retrain it."
            )
        return metadata[key]

    def compute(self, ctx: "DataContext") -> dict[str, dict[str, float]]:
        """Return ``{instrument_id: {"ml_score": score}}`` over the universe.

        An instrument whose feature row cannot be built is OMITTED rather than
        scored 0.0 — under the ``AlphaFamilyLike`` contract absence means "not
        scored", and a fabricated zero would read downstream as a genuine
        neutral view.

        Raises:
            MLFeatureUnavailableError: a declared feature has no source in this
                context, the bar is outside an alpha's stored score extent, or no
                instrument resolves at all — never a silent empty panel.
        """
        model = self._ensure_loaded()
        # The last COMPLETED bar's start: ctx.timestamp is that bar's end.
        signal_row_at = ctx.timestamp - FREQUENCY_DELTAS[ctx.bar_grid.bar_frequency]
        self._raise_if_outside_signal_extent(signal_row_at)

        active_members = set(ctx.universe.active()) if self._per_date_membership else None
        grid_membership = ctx.bar_grid.membership if self._per_date_membership else None
        signal_day = signal_row_at.date()

        rows: list[np.ndarray] = []
        scored_instruments: list[str] = []
        for instrument_id in self._scored_universe:
            if active_members is not None and instrument_id not in active_members:
                continue
            if grid_membership is not None and not grid_membership.is_member(
                instrument_id, signal_day
            ):
                continue
            row = self._feature_row(ctx, instrument_id, signal_row_at)
            if row is None:
                continue
            rows.append(row)
            scored_instruments.append(instrument_id)

        if not rows:
            raise MLFeatureUnavailableError(
                model_version=self._model_version,
                feature="*",
                reason=(
                    f"no feature of any of {len(self._scored_universe)} instrument(s) "
                    f"resolves at {ctx.timestamp.isoformat()}"
                ),
            )

        matrix = np.vstack(rows)
        if self._cs_rank_normalize_features:
            # Same function, same instrument order, same NaN handling (missing
            # values are excluded from the ranking, then zero-filled) as the
            # training matrix — one row of the trainer's (ts, inst, feat) tensor.
            tensor = matrix[np.newaxis, :, :]
            FeatureBuilder.cs_rank_normalize_tensor(
                tensor, np.ones(tensor.shape[:2], dtype=bool), self._feature_rank_ties
            )
        matrix = np.where(np.isfinite(matrix), matrix, 0.0)

        matrix = apply_saved_feature_transform(matrix, self._metadata)
        predictions = model.predict(matrix)
        predictions = np.asarray(predictions, dtype=np.float64)
        if not np.all(np.isfinite(predictions)):
            raise ValueError(
                f"Model {self._model_version!r} produced a non-finite prediction "
                f"over {len(scored_instruments)} scored instrument(s) — refuse to "
                "average a NaN/Inf into every instrument's score below rather than "
                "silently poisoning the whole cross-section."
            )

        # Cross-sectionally demean before handing scores to the downstream
        # forecaster/constructor. This family feeds a CrossSectionalStrategy
        # whose whole point is a relative long-short split —
        # ScoreProportionalConstructor decides LONG vs SHORT purely by sign
        # (portfolio_constructor.py). Several label types the trainer supports
        # (cs_rank, binary, price_flips, abs_return) are non-negative by
        # construction — a model regressing toward one of those targets emits
        # predictions that are virtually never negative, so an undemeaned score
        # collapses the strategy to long-only regardless of the model's actual
        # cross-sectional skill. Subtracting this bar's cross-sectional MEAN
        # restores the "only relative ordering matters" contract
        # IdentityForecaster documents, without changing IdentityForecaster
        # itself (it is correctly generic for families whose scores are
        # already zero-centered, e.g. the z-score-based strategies). Mean, not
        # median, matches the existing convention: the sibling z-score alphas
        # (e.g. features/ops.py::zscore_s) already cross-sectionally
        # mean-center, so this keeps every AlphaFamily on the same centering
        # rule rather than introducing a second one.
        # Equal predictions are no view: their mean can be off by one rounding step, which
        # score-proportional sizing would scale up to a full one-sided book.
        flat = np.ptp(predictions) == 0
        predictions = np.zeros_like(predictions) if flat else predictions - predictions.mean()
        return {
            instrument_id: {ML_SCORE_FEATURE_NAME: float(score)}
            for instrument_id, score in zip(scored_instruments, predictions, strict=False)
        }

    def _raise_if_outside_signal_extent(self, signal_row_at: "datetime") -> None:
        """Refuse a bar outside an alpha's stored scores rather than zero-fill it.

        Signal parquets are written by offline evaluation only. Before the first
        or past the newest stored score every instrument's value is missing, so
        the column would be zero-filled on every row — the model scoring a
        feature it never saw as 0.0. Interior gaps stay NaN, as in training.
        """
        for name, alpha_id in self._alpha_columns.items():
            extent = self._alpha_extents.get(name)
            if extent is None or not extent[0] <= signal_row_at <= extent[1]:
                raise MLFeatureUnavailableError(
                    model_version=self._model_version,
                    feature=name,
                    reason=(
                        f"bar {signal_row_at.isoformat()} is outside alpha {alpha_id!r}'s "
                        f"stored score extent {extent or 'empty'}"
                    ),
                )

    def _alpha_window(
        self,
        ctx: "DataContext",
        instrument_id: str,
        name: str,
        signal_row_at: "datetime",
        lookback: int,
    ) -> list[float]:
        """The trailing ``lookback`` stored scores ending at ``signal_row_at``.

        Empty when the instrument has no finite score keyed exactly at that bar —
        the trainer joins signal rows to bars on the exact timestamp, so an older
        row is not this bar's feature. The history is what the trainer's MedMAD
        clip saw for this column:

        * alpha-only model — the trainer's index is the alpha frames' union, and
          the clip measures against prior FINITE values, so the finite rows of
          this alpha (another alpha's timestamps are not history);
        * with ``raw_ohlcv`` — alpha is left-joined onto the BAR index, so only
          rows on the bar grid count; a signal finer than the grid contributes
          nothing off-grid. NaN where a grid bar has no score, as in the join
          (exact on a gap-free window, as for the raw columns). A session grid
          matches a score by its UTC date (the latest of that date), as the store
          matches daily bars: they may be stamped at the close or at local midnight.
        """
        series = self._alpha_series.get((instrument_id, name))
        if series is None:
            return []
        stamps, values = series
        at = pd.Timestamp(signal_row_at).value
        end = int(np.searchsorted(stamps, at, side="right"))
        if end == 0 or stamps[end - 1] != at:
            return []
        if FeatureSourceKind.RAW_OHLCV not in self._feature_set or lookback == 1:
            return values[max(0, end - lookback) : end].tolist()
        # One grid window per bar, shared by every (instrument, feature) lookup.
        bar_grid, window_end = ctx.lookback_window(instrument_id, signal_row_at)
        if self._grid_window_key != (at, lookback, bar_grid.market_calendar):
            grid = pd.DatetimeIndex(bar_grid.points_ending_at(window_end, lookback))
            self._grid_window = grid.as_unit("ns").asi8
            self._grid_window_key = (at, lookback, bar_grid.market_calendar)
        wanted = self._grid_window
        # Cut at ``end``: a session window may close after the row, and a later score
        # is not history.
        first = int(np.searchsorted(stamps, wanted[0]))
        keys = stamps[first:end]
        if bar_grid.market_calendar is not MarketCalendar.CONTINUOUS:
            keys = keys - keys % _DAY_NS
        pos = np.searchsorted(keys, wanted, side="right") - 1
        return np.where(keys[pos] == wanted, values[first:end][pos], np.nan).tolist()

    def _feature_row(
        self, ctx: "DataContext", instrument_id: str, signal_row_at: "datetime"
    ) -> Optional[np.ndarray]:
        """Build one instrument's feature vector, or None when unavailable.

        Exactly ONE value per feature name — the value at the current bar (read
        with ``MEDMAD_ROLL_CAP`` prior bars when the model was trained on
        MedMAD-clipped features, so the trainer's clip can be replayed; exact on
        a gap-free window — the trainer measures against the prior
        ``MEDMAD_ROLL_CAP`` finite values, so a missing bar inside the window
        shortens the replayed history). This
        matches the training matrix, which carries one column per feature name:
        the trainer's ``lookbacks`` sizes the history window it must LOAD, it
        does not expand each feature into ``lookbacks`` columns. Requesting a
        wider window here would hand the model a matrix of the wrong width.

        A missing or non-finite value is returned as NaN; ``compute`` zero-fills
        it after any cross-sectional ranking, exactly as the training matrix
        encodes "no value here" (ranked without it, then 0.0). A row where NO
        field resolves returns None instead — that is an absent instrument, not
        a neutral one, and the ``AlphaFamilyLike`` contract says absence means
        "not scored" rather than "scored zero".
        """
        medmad = self._feature_normalization is FeatureNormalizationKind.MEDMAD
        lookback = MEDMAD_ROLL_CAP + 1 if medmad else 1
        values: list[float] = []
        resolved_any = False
        for name in self._feature_names:
            if name in self._alpha_columns:
                window = self._alpha_window(ctx, instrument_id, name, signal_row_at, lookback)
            else:
                try:
                    window = ctx.get_field(instrument_id, name, lookback)
                except UnknownFieldError as exc:
                    # A column the model was fit on that this context cannot
                    # serve at all. Zero-filling it is how every alpha_pool
                    # model used to trade nothing without anyone noticing.
                    raise MLFeatureUnavailableError(
                        model_version=self._model_version,
                        feature=name,
                        reason="the data context serves no field by that name",
                    ) from exc
                except FieldCoverageError:
                    # No value for this instrument yet: encoded the same way
                    # the training matrix encoded a missing value.
                    values.append(np.nan)
                    continue
            if not window:
                values.append(np.nan)
                continue
            value = float(window[-1])
            if not np.isfinite(value):
                values.append(np.nan)
                continue
            if medmad:
                history = np.asarray(window, dtype=np.float64)
                value = float(
                    FeatureBuilder.medmad_clip_series(
                        history, self._feature_normalization_clip, MEDMAD_ROLL_CAP
                    )[-1]
                )
            values.append(value)
            resolved_any = True
        if not resolved_any:
            return None
        return np.asarray(values, dtype=np.float64).reshape(1, -1)
