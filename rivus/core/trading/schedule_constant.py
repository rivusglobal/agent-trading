"""Constants for the bot run schedule."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Final

RUN_SCHEDULE_FIELD: Final[str] = "run_schedule"
LAST_SCHEDULER_STOP_FIELD: Final[str] = "last_scheduler_stop"
MANUAL_OVERRIDE_FIELD: Final[str] = "manual_override"
# Config keys owned by the scheduler modules: the generic store create/update refuse them.
RESERVED_CONFIG_FIELDS: Final[frozenset[str]] = frozenset(
    {RUN_SCHEDULE_FIELD, LAST_SCHEDULER_STOP_FIELD, MANUAL_OVERRIDE_FIELD}
)

LAST_STOP_ENGINE_ID_KEY: Final[str] = "engine_id"
LAST_STOP_RECORDED_AT_KEY: Final[str] = "recorded_at_utc"
# Neutral names for error messages about stored state.
CONFIG_LABEL: Final[str] = "strategy config"
SCHEDULE_LABEL: Final[str] = "run schedule"
SCHEDULER_STOP_LABEL: Final[str] = "scheduler-stop record"
OVERRIDE_LABEL: Final[str] = "manual-override latch"

# The product's authority for a config's deploy mode (the schedule pass reads nothing else).
CONFIG_META_KEY: Final[str] = "_meta"
CONFIG_META_MODE_KEY: Final[str] = "mode"
# ``_meta`` marker on a config created only to carry the schedule of a catalog paper bot.
CATALOG_SHADOW_META_KEY: Final[str] = "shadow_of_catalog"
CONFIG_TOP_MODE_KEY: Final[str] = "mode"

# An ALWAYS_ON schedule has no window occurrence; this instant is its one
# permanent "window" so the manual-stop latch has a stable identity to compare.
ALWAYS_ON_WINDOW_ID: Final[datetime] = datetime(1970, 1, 1, tzinfo=timezone.utc)

# Names the tz database lists (or resolves) that are not IANA zones: the local-time link, the
# POSIX rule file and the placeholder zone. ``available_timezones()`` omits only the second.
NON_ZONE_TIMEZONE_NAMES: Final[frozenset[str]] = frozenset({"localtime", "posixrules", "Factory"})

# Upper bound on windows in one schedule (API boundary; 7 weekdays x a handful of sessions).
MAX_RUN_WINDOWS: Final[int] = 50
MIN_WEEKDAY: Final[int] = 0
MAX_WEEKDAY: Final[int] = 6
HH_MM_PATTERN: Final[str] = r"^([01]\d|2[0-3]):[0-5]\d$"
# Local start days examined for an occurrence containing "now". A continuous active run is
# traced back through chained/overlapping occurrences. Every instant from local midnight of
# day CHAIN_HORIZON_DAY_OFFSET onward is covered by an examined occurrence (an occurrence
# covering it starts that day or the day before), and that span holds every weekday, so a
# chain reaching back to it covers the whole weekly pattern and never ended. The examined
# days reach one day further back than the horizon for the wrapping occurrence that
# starts the day before it.
CHAIN_HORIZON_DAY_OFFSET: Final[int] = -7
DAYS_BEFORE_TODAY_TO_CHECK: Final[tuple[int, ...]] = tuple(range(CHAIN_HORIZON_DAY_OFFSET - 1, 1))

SCHEDULE_HASH_SEPARATOR: Final[str] = "|"
TIME_FORMAT: Final[str] = "%H:%M"

WINDOW_EMPTY_EVENT: Final[str] = "run_schedule_window_empty"
EMPTY_WINDOW_LOG_CACHE_SIZE: Final[int] = 1024
SCHEDULE_BOT_INVALID_EVENT: Final[str] = "run_schedule_bot_invalid"
SCHEDULED_BOT_SKIPPED_EVENT: Final[str] = "run_schedule_bot_skipped"
POOL_IDLE_EVENT: Final[str] = "run_schedule_pool_idle"
LIVE_SKIPPED_EVENT: Final[str] = "run_schedule_live_skipped"
LIVE_ENGINE_UNREADABLE_CONFIG_EVENT: Final[str] = "run_schedule_live_engine_unreadable_config"

SCHEDULE_ACTION_EVENT: Final[str] = "run_schedule_action"
SCHEDULE_ACTION_FAILED_EVENT: Final[str] = "run_schedule_action_failed"
SCHEDULE_STATE_WRITE_FAILED_EVENT: Final[str] = "run_schedule_state_write_failed"
SCHEDULE_STATE_CLEAR_FAILED_EVENT: Final[str] = "run_schedule_state_clear_failed"
SCHEDULE_PASS_EVENT: Final[str] = "run_schedule_pass"
SCHEDULE_DEADLINE_DEFERRED_EVENT: Final[str] = "run_schedule_deadline_deferred"
SCHEDULE_STOP_STUCK_EVENT: Final[str] = "run_schedule_stop_stuck"

# The product runs the pass from a dedicated ``run_schedule`` tick at this cadence (see the
# wiring notes). A window therefore starts or ends up to one interval after its nominal time.
RUN_SCHEDULE_TICK_INTERVAL_SECS: Final[int] = 300

# How long a scheduler stop may stay in progress (row RUNNING, intent already off) before the
# pass treats it as stuck: it re-issues the stop in an inactive window and logs an ERROR. It
# must exceed one tick interval, or a stop issued on one tick would read as stuck on the next
# tick, before the worker has had a full interval to finish it.
STOP_IN_PROGRESS_GRACE_SECS: Final[int] = 2 * RUN_SCHEDULE_TICK_INTERVAL_SECS

# The tick's claim timeout equals one interval. The pass stops starting work at an ABSOLUTE
# monotonic deadline, ``pass_deadline_monotonic(claim_started)``: the claim start plus the
# timeout minus the headroom, so time spent loading bots before the pass counts. The headroom
# leaves a minute to log the summary, release the claim and let a slow in-flight call return;
# bots not reached are deferred to the next pass.
RUN_SCHEDULE_TICK_TIMEOUT_SECS: Final[int] = RUN_SCHEDULE_TICK_INTERVAL_SECS
PASS_DEADLINE_HEADROOM_SECS: Final[int] = 60

# Start jitter is whole minutes in [0, MAX_START_JITTER_MINUTES]: it spreads co-scheduled
# starts across passes (history seeding thundering herd) and stays below one tick interval, so
# a bot waits at most one pass.
MAX_START_JITTER_MINUTES: Final[int] = 4
# A window shorter than one tick interval plus the largest jitter can pass its whole length
# in WAIT_JITTER (a 5-minute window with 3 minutes of jitter is seen at +0, +5 and +10) and
# never start, so a schedule is refused when set if any window is shorter than this.
MIN_WINDOW_DURATION_SECS: Final[int] = (
    RUN_SCHEDULE_TICK_INTERVAL_SECS + MAX_START_JITTER_MINUTES * 60
)

LIVE_SKIP_REASON_NOT_ALLOWED: Final[str] = "live_not_allowed"
LIVE_SKIP_REASON_UNCONFIRMED: Final[str] = "live_confirmation_missing_or_stale"

JITTER_DIGEST_BYTES: Final[int] = 8

# Stored shape of RunSchedule (config-store boundary).
SCHEDULE_MODE_KEY: Final[str] = "mode"
SCHEDULE_TZ_KEY: Final[str] = "tz"
SCHEDULE_SET_AT_KEY: Final[str] = "set_at_utc"
SCHEDULE_WINDOWS_KEY: Final[str] = "windows"
SCHEDULE_LIVE_CONFIRMATION_KEY: Final[str] = "live_confirmation"
WINDOW_WEEKDAYS_KEY: Final[str] = "weekdays"
WINDOW_START_KEY: Final[str] = "start"
WINDOW_END_KEY: Final[str] = "end"
CONFIRMATION_USER_KEY: Final[str] = "confirmed_by_user_id"
CONFIRMATION_AT_KEY: Final[str] = "confirmed_at_utc"
CONFIRMATION_CONFIG_KEY: Final[str] = "config_id"
CONFIRMATION_HASH_KEY: Final[str] = "schedule_hash"

SCHEDULE_NOTE_SET: Final[str] = "run_schedule set"
SCHEDULE_NOTE_CLEARED: Final[str] = "run_schedule cleared"
SCHEDULE_NOTE_LIVE_CONFIRMED: Final[str] = "run_schedule live confirmation"
SCHEDULE_NOTE_SCHEDULER_STOP: Final[str] = "run_schedule scheduler stop recorded"
SCHEDULE_NOTE_SCHEDULER_STOP_CLEAR: Final[str] = "run_schedule scheduler stop cleared"
SCHEDULE_NOTE_OVERRIDE_LATCH: Final[str] = "run_schedule manual override latched"
SCHEDULE_NOTE_OVERRIDE_CLEAR: Final[str] = "run_schedule manual override cleared"

# Stored shape of an engine job row (RivusJobStore engine meta, written by
# ``build_engine_job_meta``), read at the row-mapper boundary.
ENGINE_ROW_LABEL: Final[str] = "engine row"
ENGINE_ROW_ID_KEY: Final[str] = "job_id"
ENGINE_ROW_STATUS_KEY: Final[str] = "status"
ENGINE_ROW_CONFIG_KEY: Final[str] = "config"
ENGINE_ROW_STRATEGY_ID_KEY: Final[str] = "strategy_id"
ENGINE_ROW_CREATED_AT_KEY: Final[str] = "created_at"
ENGINE_ROW_FINISHED_AT_KEY: Final[str] = "finished_at"
ENGINE_ROW_LEASE_EXPIRES_AT_KEY: Final[str] = "lease_expires_at"
ENGINE_ROW_EXECUTION_SITE_KEY: Final[str] = "execution_site"
