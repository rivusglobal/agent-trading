"""The single declaration site for every background tick's cadence; no interval literal
elsewhere (``tests/rivus/test_tick_cadence.py`` scans). Pure stdlib: the trading
scheduler imports it at module scope.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

from rivus.core.trading.schedule_constant import RUN_SCHEDULE_TICK_INTERVAL_SECS

# 600 s, not 300: the wake candidates query bounds the per-tick cost, and no user's cadence is
# finer than the 1 h active-jobs floor, so a 10-minute grain loses nothing a user can see.
PERSONAL_AGENT_TICK_INTERVAL_SECS: Final[int] = 600
TRACKING_TICK_INTERVAL_SECS: Final[int] = 600

# Every tick Lambda shares one timeout, declared here for the same reason the
# intervals are: ``lambda_control_plane.tf``'s ``aws_lambda_function.tick``
# restates it, and ``tests/rivus/test_tick_cadence.py`` fails on divergence.
#
# Work that runs INSIDE a tick derives its own time budget from this rather
# than from a second literal. That is not a style point: the ml_train bar
# preflight ran unbudgeted here, the runtime killed the invocation mid-probe
# with no exception and no log, and the job sat at phase='dispatching'
# forever. See
# ``rivus.core.contracts.rivus_constant.ML_PREFLIGHT_TICK_BUDGET_S``.
TICK_LAMBDA_TIMEOUT_SECS: Final[int] = 300


@dataclass(frozen=True)
class TickCadence:
    kind: str
    interval_secs: int
    rationale: str


TICK_REGISTRY: dict[str, TickCadence] = {
    "scheduler": TickCadence(
        kind="scheduler",
        interval_secs=1800,
        rationale="CAS-on-next_run scheduling granularity; no lease TTL constraint.",
    ),
    "watchdog": TickCadence(
        kind="watchdog",
        interval_secs=60,
        rationale=(
            "1-minute floor accepted vs the 90s engine lease "
            "TTL in rivus/application/compute/jobs/lease.py. DO NOT change without revisiting "
            "that TTL."
        ),
    ),
    "cleanup": TickCadence(
        kind="cleanup",
        interval_secs=300,
        rationale=(
            "Cleanup sweep granularity (workspace reclaim, backtest "
            "admission-slot reclaim, orphaned/batch backtest sweep); read scope "
            "is bounded. No catalog-health check: it is "
            "startup-only (amended 2026-10-21). Does NOT include the "
            "campaign-reconcile / suspended-resume legs -- see 'campaigns' below "
            "(they were split out over RCU cost, not cadence taste)."
        ),
    ),
    "ml_watcher": TickCadence(
        kind="ml_watcher",
        interval_secs=60,
        rationale=(
            "This tick is the SOLE owner of ml_watcher. The ECS "
            "in-process loop that dual-ran it is deleted -- it restated cadence "
            "on the host as _ML_WATCHER_LOOP_INTERVAL_S=5.0 and so "
            "ran this 60s obligation at 12x the declared rate, paying a store "
            "read plus one compute-worker HTTP call per inflight job each pass. "
            "1 minute is EventBridge rate()'s sub-minute floor and is now the "
            "real dispatch latency for a pending ml_train job, not a backstop. "
            "DO NOT add a second owner to shorten it."
        ),
    ),
    "campaigns": TickCadence(
        kind="campaigns",
        interval_secs=300,
        rationale=(
            "An earlier decision set this to 1800s against a measured ~57,000 "
            "RCU/call whole-namespace list_autoresearch_jobs() scan. That number "
            "no longer describes anything this tick does, and it was the only "
            "quantitative basis for 1800s. Two things changed: the tick selects "
            "running+suspended rows via one GSI-B query "
            "(select_campaigns_tick_entries), and _scan_meta now "
            "delegates unconditionally to _scan_meta_via_gsi, so even the "
            "whole-namespace read is 126 RCU for 786 rows on prod -- not 57,000. "
            "Re-derived against the CURRENT query, measured on the prod table "
            "(PAY_PER_REQUEST, GSI-B projection ALL): selection is 1.0 RCU/call "
            "(running# 0.5 + suspended# 0.5), and the child-compute reconcile's "
            "seven per-status compute-eval-jobs queries -- which run BEFORE any "
            "per-campaign throttle, and are 94% of the cost -- are 16.5 RCU/call. "
            "~17.5 RCU total. At 300s that is 5,040 RRU/day against 840 at 1800s: "
            "+4,200 RRU/day, about $0.016/month on-demand. What the shorter "
            "cadence buys is orphan-campaign recovery latency -- a 180s driver "
            "lease plus the tick, so ~33 min before and ~8 min now. The "
            "per-campaign reconcile work is deliberately NOT sped up: "
            "_CAMPAIGN_CHILD_COMPUTE_RECONCILE_INTERVAL_SECS declares its own "
            "1800s rather than deriving it from this entry, precisely so lowering "
            "this cadence cannot silently multiply per-campaign writes. DO NOT "
            "lower further without re-deriving the RCU budget the same way."
        ),
    ),
    "autoresearch_events": TickCadence(
        kind="autoresearch_events",
        interval_secs=60,
        rationale=(
            "Sole owner of autoresearch campaign advancement -- durable "
            "event dispatch, AWS Batch terminal reconcile, and the agent-campaign "
            "zombie reap. Replaces server.py's _poll_batch_autoresearch_events "
            "ECS loop, which restated its cadence on the host as "
            "_AUTORESEARCH_BATCH_POLL_INTERVAL = 5 and could not be "
            "moved anywhere at all: it selected campaigns from the process-global "
            "_autoresearch_jobs dict and kept its cursor in _autoresearch_event_"
            "seq / _autoresearch_last_event_at, so a campaign only ever advanced "
            "on whichever container had hydrated it. Selection is now one "
            "status-filtered GSI query over RUNNING campaigns "
            "(list_autoresearch_jobs_by_status) -- explicitly NOT the "
            "whole-namespace list_autoresearch_jobs() scan (~57,000 RCU/call) "
            "that forces 'campaigns' onto 1800s -- and the cursor is a "
            "durable field on the job row, so this is affordable at "
            "EventBridge rate()'s 1-minute floor. That floor is also the real "
            "UI-visible latency for a campaign's status flip, not a backstop. "
            "DO NOT add a second owner to shorten it."
        ),
    ),
    "run_schedule": TickCadence(
        kind="run_schedule",
        interval_secs=RUN_SCHEDULE_TICK_INTERVAL_SECS,
        rationale=(
            "Sole owner of the per-bot run-schedule enforcer pass "
            "(rivus.application.trading.schedules.schedule_pass). Its own tick, not the 60s "
            "watchdog: the pass "
            "reads every scheduled bot's config and latest engine row, which the "
            "watchdog's 90s-lease budget must not pay each minute. The cadence is the "
            "constant the pass's stop grace, start jitter and deadline are derived "
            "from (run_schedule_constant), so it is declared there, once. DO NOT "
            "lower it without re-deriving STOP_IN_PROGRESS_GRACE_SECS."
        ),
    ),
    "personal_agent": TickCadence(
        kind="personal_agent",
        interval_secs=PERSONAL_AGENT_TICK_INTERVAL_SECS,
        rationale=(
            "Sole owner of the per-user personal-agent sweep "
            "(rivus.agents.personal.watch.sweep): job-state alerts and scheduled wakes. The "
            "cadence "
            "is the polling grain only; each user's own cadence (6 h base, backed off to 24 h, "
            "1 h while a job runs) is enforced by next_wake_run, and one "
            "indexed query names the only users who could be due, so a tick that finds nobody "
            "due reads no wake history and no job row. Declared in "
            "personal_agent_sweep/constant.py. Not an agent-worker loop, never a "
            "chat session."
        ),
    ),
    "tracking": TickCadence(
        kind="tracking",
        interval_secs=TRACKING_TICK_INTERVAL_SECS,
        rationale=(
            "Sole owner of the tracking pass (rivus.agents.personal.watch.tracking): plain code "
            "compares each tracking user's stored bot and run records and saves one message per "
            "new event. No AI call and no allowance. Its own tick, not a phase of personal_agent: "
            "a slow model call there must never delay a failed-bot message. The interval is what "
            "the app promises the user, so a change here is a change of product text."
        ),
    ),
}

# Process-local cadence — NOT an EventBridge / Lambda tick. Kept outside
# TICK_REGISTRY on purpose: Product's lambda_tick_kinds / _TICK_EXECUTORS are
# asserted 1:1 against that dict, and a session-directory heartbeat can only
# run inside the process that owns the SessionManager.
SESSION_DIRECTORY_HEARTBEAT = TickCadence(
    kind="session_directory_heartbeat",
    interval_secs=60,
    rationale=(
        "Every directory-registered SessionManager publishes its own "
        "liveness on this cadence via attach_session_directory. Must stay "
        "strictly below the derived heartbeat TTL (asserted >= 3x this "
        "interval in rivus.agents.runtime.sessions.session_directory). DO NOT piggyback on the "
        "cleanup idle sweep — that obligation is process-local and "
        "express-server-only."
    ),
)
