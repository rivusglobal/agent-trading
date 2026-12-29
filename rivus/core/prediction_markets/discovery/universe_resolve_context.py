"""The inputs one backtest-window prediction-universe resolve shares across its filters."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Optional

from rivus.core.prediction_markets.scoring_token_budget import ScoringTokenBudget
from rivus.core.prediction_markets.stored_coverage_gate import StoredCoverageEnsure


@dataclass(frozen=True)
class UniverseResolveContext:
    """Inputs shared by all rolling-universe resolvers for one backtest run."""

    backtest_start: str
    backtest_end: str
    backtest_start_dt: datetime
    backtest_end_dt: datetime
    nba_prices_parquet_path: Optional[str]
    bar_frequency: str
    # The launcher's NBA/sports fetch step the stored-coverage gate ensures through.
    stored_coverage_ensure: StoredCoverageEnsure
    # The owner's LLM token budget an LLM-scored (described-events) filter checks and charges.
    scoring_token_budget: ScoringTokenBudget
    # Owning user for token-budget attribution on LLM-scored filters (see
    # RivusConfig.user_id, worker-injected — never caller-supplied). None means
    # no job identity is available (e.g. CLI/test paths); LLM calls that need
    # it then skip budget enforcement rather than fabricate an identity.
    user_id: Optional[str] = None
