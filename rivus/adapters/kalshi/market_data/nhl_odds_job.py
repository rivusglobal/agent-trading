"""FieldStore ingestion job for Kalshi KXNHLGAME 1m bars & pre-puck-drop snapshots.

Request vocabulary (``RequestKey.SOURCE_OWNED``, ``owned_scope=("nhl",)``):
- Empty ``instruments`` or ``("nhl",)``: discovers NHL games over ``[start, end]`` via the
  Polymarket Gamma + ESPN scoreboard join and writes under ``polymarket_sports:nhl-<slug>``.
- Explicit NHL game IDs: ``polymarket_sports:nhl-<away>-<home>-<YYYY-MM-DD>`` (or bare
  ``nhl-<away>-<home>-<YYYY-MM-DD>``) -> writes under ``polymarket_sports:<slug>``.
- Non-NHL instruments fail loudly with :class:`SourceCannotServeInstrumentError`.
"""

from __future__ import annotations

from rivus.adapters.kalshi.market_data.constant import (
    CLIENT_KALSHI_NHL_ODDS,
    KALSHI_NHL_ODDS_CLI_NAME,
)
from rivus.adapters.kalshi.market_data.sports_matcher import NHL_MATCH_SPEC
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

NHL_JOB_SPEC = KalshiSportsJobSpec(
    client=CLIENT_KALSHI_NHL_ODDS,
    cli_name=KALSHI_NHL_ODDS_CLI_NAME,
    match_spec=NHL_MATCH_SPEC,
)


def run_kalshi_nhl_odds_job(
    *,
    scope: FieldJobScope,
    dry_run: bool = False,
    events: list[dict[str, object]] | None = None,
    ports: KalshiSportsOddsPorts | None = None,
) -> KalshiSportsOddsRunResult:
    """Ingest Kalshi NHL 1m candlesticks & strict-PIT pre-puck-drop snapshots over ``scope``."""
    return run_kalshi_sports_odds_job(
        job_spec=NHL_JOB_SPEC,
        scope=scope,
        dry_run=dry_run,
        events=events,
        ports=ports,
    )


def run_source(request: IngestionRequest, ctx: IngestionContext) -> IngestionOutcome:
    """``IngestionSource`` runner entrypoint for ``kalshi_nhl_odds``."""
    return run_sports_source(NHL_JOB_SPEC, request, ctx)
