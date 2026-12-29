"""Public package for submitted user code (strategies, alphas, formula families).

To record an agent's decisions from your own process, see ``rivus_sdk.local``."""

from __future__ import annotations

from rivus.core.backtesting.market_context import MarketContext
from rivus.core.backtesting.strategy_base import StrategyBase
from rivus.core.backtesting.strategy_evaluation_diagnostics import StrategyEvaluationDiagnostics
from rivus.core.contracts.portfolio import Portfolio, Position
from rivus.core.contracts.signal import Signal, SignalOrderType, SignalType
from rivus.core.contracts.target_weight_domain import notional_to_target_weight
from rivus.core.infra.storage.alpha_identity import OwnerSegment
from rivus.core.market_data.bars.bar_builder import FREQUENCY_DELTAS, Bar, Frequency
from rivus.core.market_data.fields.constant import (
    FIELD_CLOSE,
    FIELD_HIGH,
    FIELD_LOW,
    FIELD_OPEN,
    FIELD_VOLUME,
)
from rivus.core.market_data.fields.contract_terms import ContractTerms
from rivus.core.market_data.fields.data_context import DataContext
from rivus.core.market_data.fields.errors import FieldCoverageError, UnknownFieldError
from rivus.core.market_data.fields.ingestion.wallet.position_snapshot_row import (
    WalletPositionSnapshotRow,
)
from rivus.core.market_data.fields.instrument_meta import InstrumentMeta
from rivus.core.prediction_markets.contracts.prediction_contract_spec import (
    PredictionContractSpec,
    direction_window_start,
)
from rivus.core.research.features.alpha.context import AlphaContext
from rivus.core.research.features.alpha.family import AlphaDefinition, AlphaFamily
from rivus.core.research.features.bar.utils import bars_to_arrays
from rivus.core.research.features.family.context_kind import FamilyContextKind
from rivus.core.research.features.field.formula_alpha_family import FieldFormulaAlphaFamily
from rivus.core.research.features.formula.alpha_family import FormulaAlphaFamily
from rivus.core.research.ml.model_alpha_family import ML_SCORE_FEATURE_NAME, MLModelAlphaFamily
from rivus.core.research.ml.target.result import TargetResult
from rivus.core.strategies.pipeline.alpha.scores import AlphaScores
from rivus.core.strategies.pipeline.alpha.scoring import AlphaScoring
from rivus.core.strategies.pipeline.books.ml_score_book import MLScoreBookStrategy, RebalanceCadence
from rivus.core.strategies.pipeline.books.optimized_book import score_z, solve_optimized_book
from rivus.core.strategies.pipeline.books.types import OptimizedBookProblem
from rivus.core.strategies.pipeline.combination_method import CombinationMethod
from rivus.core.strategies.pipeline.combined_alpha_family import CombinedAlphaFamily
from rivus.core.strategies.pipeline.construction import ConstructedBookStrategy
from rivus.core.strategies.pipeline.cross_sectional_strategy import CrossSectionalStrategy
from rivus.core.strategies.pipeline.forecaster import IdentityForecaster
from rivus.core.strategies.pipeline.order_type import OrderType
from rivus.core.strategies.pipeline.portfolio_constructor import TopNConstructor, TradingIntent
from rivus.core.strategies.pipeline.score_sign import ScoreSign
from rivus.core.strategies.pipeline.side import Side
from rivus.core.strategies.pipeline.strategy import Strategy
from rivus.core.strategies.pipeline.views.pending_order_view import (
    PendingOrderInfo,
    PendingOrderView,
)
from rivus.core.strategies.risk.types import OptimizationResult, OptimizationStatus
from rivus.core.trading.engine.config import VALID_FREQUENCIES
from rivus.core.trading.stale_price_exit_tracker import StalePriceExitTracker
from rivus_sdk.alpha_candidate import AlphaCandidate
from rivus_sdk.market_data_context import MarketDataContext
from rivus_sdk.result import AlphaResult
from rivus_sdk.types import AlphaSignalMap

__all__ = [
    "AlphaCandidate",
    "AlphaContext",
    "AlphaDefinition",
    "AlphaFamily",
    "AlphaResult",
    "AlphaScores",
    "AlphaScoring",
    "AlphaSignalMap",
    "Bar",
    "CombinationMethod",
    "CombinedAlphaFamily",
    "ConstructedBookStrategy",
    "ContractTerms",
    "CrossSectionalStrategy",
    "DataContext",
    "FIELD_CLOSE",
    "FIELD_HIGH",
    "FIELD_LOW",
    "FIELD_OPEN",
    "FIELD_VOLUME",
    "FREQUENCY_DELTAS",
    "FamilyContextKind",
    "FieldCoverageError",
    "FieldFormulaAlphaFamily",
    "FormulaAlphaFamily",
    "Frequency",
    "IdentityForecaster",
    "InstrumentMeta",
    "ML_SCORE_FEATURE_NAME",
    "MLModelAlphaFamily",
    "MLScoreBookStrategy",
    "MarketContext",
    "MarketDataContext",
    "OptimizationResult",
    "OptimizationStatus",
    "OptimizedBookProblem",
    "OrderType",
    "OwnerSegment",
    "PendingOrderInfo",
    "PendingOrderView",
    "Portfolio",
    "Position",
    "PredictionContractSpec",
    "RebalanceCadence",
    "ScoreSign",
    "Side",
    "Signal",
    "SignalOrderType",
    "SignalType",
    "StalePriceExitTracker",
    "Strategy",
    "StrategyBase",
    "StrategyEvaluationDiagnostics",
    "TargetResult",
    "TopNConstructor",
    "TradingIntent",
    "UnknownFieldError",
    "VALID_FREQUENCIES",
    "WalletPositionSnapshotRow",
    "bars_to_arrays",
    "direction_window_start",
    "notional_to_target_weight",
    "score_z",
    "solve_optimized_book",
]
