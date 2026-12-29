"""FieldStore ingestion job for Kalshi KXNBAGAME (+ KXNBACUP) 1m bars & pre-tipoff snapshots.

Request vocabulary (``RequestKey.SOURCE_OWNED``, ``owned_scope=("nba",)``):
- Empty ``instruments`` or ``("nba",)``: discovers NBA games over ``[start, end]`` via the
  Polymarket Gamma + ESPN scoreboard join and writes under ``polymarket_sports:nba-<slug>``.
- Explicit NBA game IDs: ``polymarket_sports:nba-<away>-<home>-<YYYY-MM-DD>`` (or bare
  ``nba-<away>-<home>-<YYYY-MM-DD>``) -> writes under ``polymarket_sports:<slug>``.
- Non-NBA instruments fail loudly with :class:`SourceCannotServeInstrumentError`.
"""

from __future__ import annotations

from rivus.adapters.kalshi.market_data.constant import (
    CLIENT_KALSHI_NBA_ODDS,
    KALSHI_NBA_ODDS_CLI_NAME,
)
from rivus.adapters.kalshi.market_data.sports_matcher import NBA_MATCH_SPEC
from rivus.adapters.kalshi.market_data.sports_odds_job import (
    KalshiSportsJobSpec,
    KalshiSportsOddsPorts,
    KalshiSportsOddsRunResult,
    run_kalshi_sports_odds_job,
    run_sports_source,
)
from rivus.core.market_data.fields.ingestion.field.types import FieldJobScope
from rivus.core.market_data.fields.ingestion.source_manifest import (
    IngestionContext,
    IngestionOutcome,
    IngestionRequest,
)

NBA_JOB_SPEC = KalshiSportsJobSpec(
    client=CLIENT_KALSHI_NBA_ODDS,
    cli_name=KALSHI_NBA_ODDS_CLI_NAME,
    match_spec=NBA_MATCH_SPEC,
)


def run_kalshi_nba_odds_job(
    *,
    scope: FieldJobScope,
    dry_run: bool = False,
    events: list[dict[str, object]] | None = None,
    ports: KalshiSportsOddsPorts | None = None,
) -> KalshiSportsOddsRunResult:
    """Ingest Kalshi NBA 1m candlesticks & strict-PIT pre-tipoff snapshots over ``scope``."""
    return run_kalshi_sports_odds_job(
        job_spec=NBA_JOB_SPEC,
        scope=scope,
        dry_run=dry_run,
        events=events,
        ports=ports,
    )


def run_source(request: IngestionRequest, ctx: IngestionContext) -> IngestionOutcome:
    """``IngestionSource`` runner entrypoint for ``kalshi_nba_odds``."""
    return run_sports_source(NBA_JOB_SPEC, request, ctx)
