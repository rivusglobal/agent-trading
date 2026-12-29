"""FieldStore ingestion job for Kalshi KXNFLGAME (+ championship) 1m bars & pre-kickoff snapshots.

Request vocabulary (``RequestKey.SOURCE_OWNED``, ``owned_scope=("nfl",)``):
- Empty ``instruments`` or ``("nfl",)``: discovers NFL games over ``[start, end]`` via the
  Polymarket Gamma + ESPN scoreboard join and writes under ``polymarket_sports:nfl-<slug>``.
- Explicit NFL game IDs: ``polymarket_sports:nfl-<away>-<home>-<YYYY-MM-DD>`` (or bare
  ``nfl-<away>-<home>-<YYYY-MM-DD>``) -> writes under ``polymarket_sports:<slug>``.
- Non-NFL instruments fail loudly with :class:`SourceCannotServeInstrumentError`.
"""

from __future__ import annotations

from rivus.adapters.kalshi.market_data.constant import (
    CLIENT_KALSHI_NFL_ODDS,
    KALSHI_NFL_ODDS_CLI_NAME,
)
from rivus.adapters.kalshi.market_data.sports_matcher import NFL_MATCH_SPEC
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

NFL_JOB_SPEC = KalshiSportsJobSpec(
    client=CLIENT_KALSHI_NFL_ODDS,
    cli_name=KALSHI_NFL_ODDS_CLI_NAME,
    match_spec=NFL_MATCH_SPEC,
)


def run_kalshi_nfl_odds_job(
    *,
    scope: FieldJobScope,
    dry_run: bool = False,
    events: list[dict[str, object]] | None = None,
    ports: KalshiSportsOddsPorts | None = None,
) -> KalshiSportsOddsRunResult:
    """Ingest Kalshi NFL 1m candlesticks & strict-PIT pre-kickoff snapshots over ``scope``."""
    return run_kalshi_sports_odds_job(
        job_spec=NFL_JOB_SPEC,
        scope=scope,
        dry_run=dry_run,
        events=events,
        ports=ports,
    )


def run_source(request: IngestionRequest, ctx: IngestionContext) -> IngestionOutcome:
    """``IngestionSource`` runner entrypoint for ``kalshi_nfl_odds``."""
    return run_sports_source(NFL_JOB_SPEC, request, ctx)
