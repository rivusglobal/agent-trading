"""Pure derivation of a game's PBP capture status from its first-seen log."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import List

from rivus.adapters.espn.market_data.constant import CaptureReason
from rivus.adapters.espn.market_data.only_pbp import needs_text
from rivus.adapters.polymarket.game_markets.forward_types import ForwardComponentStatus
from rivus.adapters.polymarket.game_markets.pbp_first_seen_log import PbpFirstSeenLog
from rivus.core.prediction_markets.data.constant import (
    FORWARD_LIVE_LAG_MAX_SECONDS,
    FORWARD_MAX_POLL_GAP_SECONDS,
    FORWARD_POLL_DEADLINE_AFTER_TIP_SECONDS,
    FORWARD_POLL_LEAD_SECONDS,
    CaptureState,
)


def lag_seconds(first_seen_utc: str, espn_wallclock: str) -> float:
    return (
        datetime.fromisoformat(first_seen_utc) - datetime.fromisoformat(espn_wallclock)
    ).total_seconds()


def pbp_capture_status(
    log: PbpFirstSeenLog, tip_utc: datetime, now: datetime
) -> ForwardComponentStatus:
    """CAPTURED only if End Game was seen, every first sighting is within the live-lag bound
    and no gap between successful polls (from the first play on) exceeds the poll-gap bound."""
    first_sightings = [r for r in log.rows() if r.revision == 0 and r.espn_wallclock]
    count = len(log.latest_rows())
    past_deadline = now > tip_utc + timedelta(seconds=FORWARD_POLL_DEADLINE_AFTER_TIP_SECONDS)
    if count == 0:
        if past_deadline:
            return ForwardComponentStatus(
                CaptureState.MISSING, CaptureReason.NEVER_POLLED, 0, "no play was ever captured"
            )
        due = now >= tip_utc - timedelta(seconds=FORWARD_POLL_LEAD_SECONDS)
        reason = CaptureReason.POLLING if due else CaptureReason.NOT_YET_DUE
        return ForwardComponentStatus(CaptureState.PENDING, reason, 0, "no plays yet")
    if not log.finished:
        if past_deadline:
            return ForwardComponentStatus(
                CaptureState.PARTIAL, CaptureReason.END_GAME_NOT_SEEN, count, "poll deadline passed"
            )
        return ForwardComponentStatus(CaptureState.PENDING, CaptureReason.POLLING, count, "live")

    if any(not r.espn_wallclock for r in log.latest_rows()):
        missing = sum(1 for r in log.latest_rows() if not r.espn_wallclock)
        return ForwardComponentStatus(
            CaptureState.PARTIAL,
            CaptureReason.PLAY_WITHOUT_WALLCLOCK,
            count,
            f"plays_without_wallclock={missing}",
        )
    if any(r.text is None and needs_text(r) for r in log.latest_rows()):
        missing = sum(1 for r in log.latest_rows() if r.text is None and needs_text(r))
        return ForwardComponentStatus(
            CaptureState.PARTIAL,
            CaptureReason.PLAY_WITHOUT_TEXT,
            count,
            f"made_shots_without_text={missing}",
        )
    lags = [lag_seconds(r.first_seen_utc, r.espn_wallclock) for r in first_sightings]
    late = sum(1 for lag in lags if lag > FORWARD_LIVE_LAG_MAX_SECONDS)
    ok_times: List[datetime] = []
    started = False
    for poll in log.polls():
        started = started or poll["plays"] > 0
        if started and poll["ok"]:
            ok_times.append(datetime.fromisoformat(poll["poll_utc"]))
    max_gap = max(
        ((b - a).total_seconds() for a, b in zip(ok_times, ok_times[1:], strict=False)), default=0.0
    )
    detail = f"late_rows={late} max_lag_s={max(lags, default=0.0):.0f} max_poll_gap_s={max_gap:.0f}"
    if log.removed_count():
        return ForwardComponentStatus(
            CaptureState.PARTIAL,
            CaptureReason.PLAYS_REMOVED,
            count,
            f"removed_plays={log.removed_count()} {detail}",
        )
    if late:
        return ForwardComponentStatus(
            CaptureState.PARTIAL, CaptureReason.LATE_FIRST_SEEN, count, detail
        )
    if max_gap > FORWARD_MAX_POLL_GAP_SECONDS:
        return ForwardComponentStatus(CaptureState.PARTIAL, CaptureReason.POLL_GAP, count, detail)
    return ForwardComponentStatus(CaptureState.CAPTURED, None, count, detail)
