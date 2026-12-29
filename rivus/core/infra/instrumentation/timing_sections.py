"""Closed set of per-section timing names for ``RequestTimingBudget``, logged as
``t_sec_<name>_ms`` and ``t_flag_<name>``.

``add_section``/``set_flag`` reject unlisted names, keeping the log key set bounded.
Names carry no tenant data.
"""

from __future__ import annotations

from typing import Final

SECTION_FIELD_PREFIX: Final[str] = "t_sec_"
SECTION_FIELD_SUFFIX: Final[str] = "_ms"
FLAG_FIELD_PREFIX: Final[str] = "t_flag_"

# GET /api/worldviews
SEC_WV_RECORDS: Final[str] = "wv_records"  # wv/ query_prefix + decode + owner filter
SEC_WV_ALPHA_COUNT: Final[str] = "wv_alpha_count"
SEC_WV_MODEL_INDEX: Final[str] = "wv_model_index"  # one GROUP BY over the owner's index rows
SEC_WV_STRATEGY_COUNT: Final[str] = "wv_strategy_count"
SEC_WV_BUILD: Final[str] = "wv_build"  # body assembly incl. feature cap lookup

# GET /api/research/configs
SEC_RC_EXECUTOR_WAIT: Final[str] = "rc_executor_wait"  # queue wait on the dedicated list pool
SEC_RC_HEADS: Final[str] = "rc_heads"
SEC_RC_EVIDENCE: Final[str] = "rc_evidence"
SEC_RC_PARAMS_MERGE: Final[str] = "rc_params_merge"
SEC_RC_LIFECYCLE: Final[str] = "rc_lifecycle"
SEC_RC_BUILD: Final[str] = "rc_build"  # per-entry dict assembly and the final concatenation

# MCP ``list_strategies``. Sequential and disjoint. Their sum against the request's wall time is the
# rest of the call (the tool wrapper, argument checks, auth).
SEC_LS_WORLDVIEW: Final[str] = "ls_worldview"  # worldview resolution and the engine build hash
SEC_LS_BACKTEST_ROWS: Final[str] = "ls_backtest_rows"  # the caller's whole backtest list
SEC_LS_RECORDS: Final[str] = "ls_records"  # head records, evidence and variants, one read
SEC_LS_ENGINES: Final[str] = "ls_engines"  # the user-wide engine projection and its bucketing
SEC_LS_PAYLOADS: Final[str] = "ls_payloads"  # one payload per strategy, filter and page
SEC_LS_ENVELOPE: Final[str] = "ls_envelope"  # response serialization

# MCP ``list_research_campaigns``. Sequential and disjoint; the sum against the request's wall time
# is the rest of the call.
SEC_LC_SCAN: Final[str] = "lc_scan"  # the caller's campaign metas, filtered and sorted
SEC_LC_HYDRATE: Final[str] = "lc_hydrate"  # the page's whole records, one query
SEC_LC_ARCHIVED: Final[str] = "lc_archived"  # the archived marks of the page
SEC_LC_STORED_DETAILS: Final[str] = "lc_stored_details"  # the page's stored details, one query
SEC_LC_ML_PROPOSALS: Final[str] = "lc_ml_proposals"  # ended ML campaigns' loop proposals
SEC_LC_BUILDS: Final[str] = "lc_builds"  # in-request detail builds of stale or absent rows

# POST /api/backtests (``routes.backtests.run_backtest_direct``). The route steps are
# disjoint and sequential. ``bt_submit`` encloses ``run_backtest_subprocess`` and so contains the
# ``bt_submit_*`` sections, which are disjoint from each other; ``bt_submit`` minus their sum is
# the rest of that function. Wall time, so a step includes any wait for an executor thread.
SEC_BT_AUTH: Final[str] = "bt_auth"
SEC_BT_WORLDVIEW_LOAD: Final[str] = "bt_worldview_load"
SEC_BT_CAMPAIGN_LOAD: Final[str] = "bt_campaign_load"
SEC_BT_DATE_PARSE: Final[str] = "bt_date_parse"
SEC_BT_PREFLIGHT: Final[str] = "bt_preflight"
SEC_BT_MEMORY_PROFILE: Final[str] = "bt_memory_profile"
SEC_BT_BUDGET_GATE: Final[str] = "bt_budget_gate"
SEC_BT_STRATEGY_DISPATCHABLE: Final[str] = "bt_strategy_dispatchable"
SEC_BT_SUBMIT: Final[str] = "bt_submit"
SEC_BT_SUBMIT_REGISTRY: Final[str] = "bt_submit_registry"
SEC_BT_SUBMIT_NORMALIZE: Final[str] = "bt_submit_normalize"
SEC_BT_SUBMIT_DEDUP: Final[str] = "bt_submit_dedup"
SEC_BT_SUBMIT_JOB_RECORD: Final[str] = "bt_submit_job_record"
SEC_BT_SUBMIT_ADMIT: Final[str] = "bt_submit_admit"
SEC_BT_SUBMIT_DISPATCH: Final[str] = "bt_submit_dispatch"
SEC_BT_SUBMIT_VIEW: Final[str] = "bt_submit_view"
SEC_BT_RESPONSE_BUILD: Final[str] = "bt_response_build"
SEC_BT_JOB_ROW_WRITE: Final[str] = "bt_job_row_write"
SEC_BT_CACHE_INVALIDATE: Final[str] = "bt_cache_invalidate"

# Compute worker ``POST /jobs`` (``submit_batch_job`` -> ``AzureBatchRegistry.create``). Wall time
# on the worker's own request log line. ``ws_registry_create`` encloses the Azure sections, which
# are sequential and disjoint; the rest of the line's duration is outside the registry.
SEC_WS_OWNER: Final[str] = "ws_owner"  # compute-owner resolution (durable row read)
SEC_WS_HOOKS: Final[str] = "ws_hooks"  # pre-dispatch check, claim, restartable meta
SEC_WS_REGISTRY_CREATE: Final[str] = "ws_registry_create"  # whole registry.create
SEC_WS_DUP_CHECK: Final[str] = "ws_dup_check"  # prior mapping read (and metering)
SEC_WS_PREPARE: Final[str] = "ws_prepare"  # _prepare_attempt (holds ws_pool_check)
SEC_WS_POOL_CHECK: Final[str] = "ws_pool_check"  # Azure get_pool / list_jobs reads
SEC_WS_CLAIM: Final[str] = "ws_claim"  # mapping compare-and-swap write
SEC_WS_CREATE_JOB: Final[str] = "ws_create_job"  # Azure create_job (incl. cold token fetch)
SEC_WS_CREATE_TASK: Final[str] = "ws_create_task"  # Azure Batch create_task
SEC_WS_TERMINATE_UPDATE: Final[str] = "ws_terminate_update"  # Azure Batch update_job(terminatejob)
# Compute worker ``GET /jobs/<id>`` (``AzureBatchRegistry.get``): each Azure read on the path.
SEC_WS_GET_TASK: Final[str] = "ws_get_task"  # Azure Batch get_task (status record, node-loss check)
SEC_WS_CONFIRM_TASK: Final[str] = "ws_confirm_task"  # Azure Batch list_tasks after a get_task 404
SEC_WS_GET_NODE: Final[str] = "ws_get_node"  # Azure Batch get_node (reclaim classification)
SEC_WS_FAILURE_OUTPUT: Final[str] = "ws_failure_output"  # first-sight failed-task output capture

# POST /api/compute-eval/dispatch (wall time of each await in the route, loop thread)
SEC_DX_AUTH: Final[str] = "dx_auth"  # caller resolution from the auth headers
SEC_DX_CAMPAIGN_READ: Final[str] = "dx_campaign_read"  # the one campaign record read
SEC_DX_SOURCE_REFS: Final[str] = "dx_source_refs"  # source-ref ownership gate (only with refs)
SEC_DX_WORLDVIEW: Final[str] = "dx_worldview"  # worldview record + body resolution
SEC_DX_PREPARE: Final[str] = "dx_prepare"  # data contract, universe as-of, preset, acceptance
SEC_DX_FACTS: Final[str] = "dx_facts"  # the one read-only DispatchFacts transaction
SEC_DX_PREFLIGHT: Final[str] = "dx_preflight"  # admission, worker POST (t_downstream_ms), writes
SEC_DX_STAMP: Final[str] = "dx_stamp"  # dispatched stamp and proposal persist, overlapped
SEC_DX_EVENT: Final[str] = "dx_event"  # compute_dispatched event

# MCP ``get_backtest_logs``. Sequential and disjoint; the sum against the request's wall time is
# the rest of the call (argument checks, redaction, the envelope).
SEC_BL_OWNER_READ: Final[str] = "bl_owner_read"  # the owned job row read
SEC_BL_WORKER_FETCH: Final[str] = "bl_worker_fetch"  # the compute worker's log window, over HTTP

# MCP ``get_backtest_artifacts``. Sequential and disjoint; the wall time left over is outside the
# tool (argument checks, auth, and any event-loop stall before the tool runs).
SEC_BA_TARGET: Final[str] = "ba_target"  # the owned job read and the result-key resolution
SEC_BA_READ: Final[str] = "ba_read"  # the blob read, decode and page slice
SEC_BA_ENVELOPE: Final[str] = "ba_envelope"  # response serialization

# POST /api/signal-coverage (``check_signal_coverage_endpoint``). Sequential and disjoint; the sum
# against the request's wall time is the rest of the call. ``sc_compute`` holds the signal blob
# reads (``t_blob_ms``) and the per-alpha judgement of the page.
SEC_SC_ENTRIES: Final[str] = "sc_entries"  # the page's pool entries and alpha refs
SEC_SC_UNIVERSE: Final[str] = "sc_universe"  # the declared universe as signal-panel fetch ids
SEC_SC_COMPUTE: Final[str] = "sc_compute"  # compute_alpha_pool_signal_coverage
SEC_SC_BADGES: Final[str] = "sc_badges"  # the per-alpha badges
# GET /api/backtests. ``bl_build`` is the await of the cached list build (a hit costs ~0);
# ``bl_jobs`` and ``bl_batches`` are the two reads inside a build, disjoint and sequential, so
# ``bl_build`` minus their sum is the snapshot sort and the executor hop. ``bl_render`` is the
# page render and JSON encode. Wall time, so a step includes any wait for a thread or the GIL.
SEC_BL_BUILD: Final[str] = "bl_build"
SEC_BL_JOBS: Final[str] = "bl_jobs"  # the standalone job rows (durable cache read + memory overlay)
SEC_BL_BATCHES: Final[str] = "bl_batches"  # the batch-parent rows
SEC_BL_RENDER: Final[str] = "bl_render"  # the page's entry build (a memoized body costs ~0)
SEC_BL_ENCODE: Final[str] = "bl_encode"  # the JSON body (a memoized body costs ~0)

# GET /api/research/ml-campaigns. Sequential and disjoint; a cached list costs ~0 for the first
# three (``mc_encode`` still runs on a cached list whose bytes are not memoized yet). ``mc_index``
# is the campaign-index read of the ML ids, ``mc_metas`` the whole-row read of those ids,
# ``mc_proposals`` the one loop-proposal read, ``mc_rows`` the per-campaign row build (the sort
# included), ``mc_encode`` the JSON body.
SEC_MC_INDEX: Final[str] = "mc_index"
SEC_MC_METAS: Final[str] = "mc_metas"
SEC_MC_PROPOSALS: Final[str] = "mc_proposals"
SEC_MC_ROWS: Final[str] = "mc_rows"
SEC_MC_ENCODE: Final[str] = "mc_encode"

# POST /api/bar-coverage. ``bc_resolve`` is the caller, worldview and fetch-id resolution before any
# object-store read; ``bc_listing`` and ``bc_bounds`` are the preflight's two wall-time phases (the
# scoped shard listings, then the shard-content boundary reads).
SEC_BC_RESOLVE: Final[str] = "bc_resolve"
SEC_BC_LISTING: Final[str] = "bc_listing"
SEC_BC_BOUNDS: Final[str] = "bc_bounds"

# MCP ``get_strategy_status``. Sequential and disjoint; the wall time left over is the engine view
# building and the envelope. ``ss_worker`` is the fan-out of per-engine trading-worker reads (each
# read is also charged to ``t_downstream_ms``).
SEC_SS_PROJECTION: Final[str] = "ss_projection"  # the runtime status projection (store reads)
SEC_SS_WORKER: Final[str] = "ss_worker"

# MCP ``start_strategy``. Sequential and disjoint;
# the wall time left over is the argument checks and the envelope. ``st_launch`` holds the
# trading-worker ``POST /jobs`` (``t_downstream_ms``) and the launch's store writes.
SEC_ST_RESOLVE: Final[str] = "st_resolve"  # worldview resolution and the start gate
SEC_ST_VARIANT: Final[str] = "st_variant"  # ensure the deploy variant
SEC_ST_LAUNCH: Final[str] = "st_launch"  # the launch primitive
SEC_ST_LIFECYCLE: Final[str] = "st_lifecycle"  # the lifecycle stamp
SEC_ST_IDENTITY: Final[str] = "st_identity"  # the execution identity of the response

# submit_user_code (``user_code_service.submit_user_code_version``): the type's interface check
# (lazy imports and the validator's smoke run), then the write lock, workspace and source-store
# writes.
SEC_UC_VALIDATE: Final[str] = "uc_validate"
SEC_UC_PERSIST: Final[str] = "uc_persist"

# GET /api/live/pnl. Sequential and disjoint, all in the one worker thread: the durable run
# records, the per-run payloads, then the JSON encode of the whole body (done off the event loop).
SEC_LP_STORE: Final[str] = "lp_store"
SEC_LP_BUILD: Final[str] = "lp_build"
SEC_LP_ENCODE: Final[str] = "lp_encode"

# GET /api/backtests/{job_id}/equity-curve. Sequential and disjoint, all in the one worker thread
# except ``ec_build`` (contains ``ec_encode``); ``ec_executor_wait`` is the queue wait on the
# dedicated assembly pool before the thread starts.
SEC_EC_EXECUTOR_WAIT: Final[str] = "ec_executor_wait"
SEC_EC_JOB: Final[str] = "ec_job"  # job row read, result key and result decode
SEC_EC_CURVE: Final[str] = "ec_curve"  # equity_history or the timeline parquet reduction
SEC_EC_POSITIONS: Final[str] = "ec_positions"  # portfolio-snapshots parquet, final row
SEC_EC_FILLS: Final[str] = "ec_fills"  # trades.json and round_trips.json read and parse
SEC_EC_BUILD: Final[str] = "ec_build"  # sections and response model; contains ec_encode
SEC_EC_ENCODE: Final[str] = "ec_encode"  # model_dump_json

# GET /api/jobs. ``jl_build`` is the await of the cached listing build (a hit costs ~0) and contains
# the three build steps, which are disjoint and sequential: the namespace reads, the per-row views,
# the sort and JSON encode. ``jl_render`` is the page filter and the join of the encoded rows.
SEC_JL_BUILD: Final[str] = "jl_build"
SEC_JL_COLLECT: Final[str] = "jl_collect"
SEC_JL_VIEWS: Final[str] = "jl_views"
SEC_JL_NORMALISE: Final[str] = "jl_normalise"
SEC_JL_RENDER: Final[str] = "jl_render"

# GET /api/ml/jobs (``rivus.entry.api.routers.ml._ml_jobs_list_body``). Sequential and
# disjoint inside one list build;
# a cached payload costs ~0 for all of them but ``mj_encode``. ``mj_collect`` is the scope read
# (SWR cache plus the in-memory overlay), ``mj_active_refresh`` the durable re-read of the running
# and queued rows, ``mj_summarize`` the per-row summaries, ``mj_tray`` the compute-job and campaign
# tray rows, ``mj_encode`` the JSON body (``mj_encode`` also runs on a cached payload whose bytes
# are not memoized yet).
SEC_MJ_COLLECT: Final[str] = "mj_collect"
SEC_MJ_ACTIVE_REFRESH: Final[str] = "mj_active_refresh"
SEC_MJ_SUMMARIZE: Final[str] = "mj_summarize"
SEC_MJ_TRAY: Final[str] = "mj_tray"
SEC_MJ_ENCODE: Final[str] = "mj_encode"

# GET /api/live/{engine_id}/logs: the wall time of the trading-worker log hop.
SEC_LL_WORKER: Final[str] = "ll_worker"

# GET /api/dashboard/snapshot (``routes.portfolio._build_dashboard_snapshot``). ``ds_fanout`` is the
# wall time of the parallel source reads; the nine source sections (engine_status ... ml_jobs) run
# in their own threads inside it, so their sum exceeds ``ds_fanout`` and the longest bounds it, and
# ``ds_engine_derive`` runs on the request thread while later reads are still in flight. After the
# fanout the four phases (needs_you, research, home_sections, running_jobs) are sequential, so
# ``ds_fanout`` plus those four is the build's wall time.
SEC_DS_FANOUT: Final[str] = "ds_fanout"
SEC_DS_ENGINE_STATUS: Final[str] = "ds_engine_status"
SEC_DS_CAMPAIGNS: Final[str] = "ds_campaigns"
SEC_DS_BOTS: Final[str] = "ds_bots"
SEC_DS_WORLDVIEW_IDS: Final[str] = "ds_worldview_ids"
SEC_DS_HIDDEN: Final[str] = "ds_hidden"
SEC_DS_ALPHA_ROWS: Final[str] = "ds_alpha_rows"
SEC_DS_STRATEGY_ROWS: Final[str] = "ds_strategy_rows"
SEC_DS_BACKTESTS: Final[str] = "ds_backtests"
SEC_DS_ML_JOBS: Final[str] = "ds_ml_jobs"
SEC_DS_ENGINE_DERIVE: Final[str] = "ds_engine_derive"
SEC_DS_NEEDS_YOU: Final[str] = "ds_needs_you"
SEC_DS_RESEARCH: Final[str] = "ds_research"
SEC_DS_HOME_SECTIONS: Final[str] = "ds_home_sections"
SEC_DS_RUNNING_JOBS: Final[str] = "ds_running_jobs"

# POST /mcp, every tool. Wall time (loop thread unless noted); the request's wall time minus
# these is the protocol parse and the middleware hops. ``mcp_verify`` is the bearer check (auth
# pool queue wait included); ``mcp_args`` is argument-model validation; ``mcp_tool_await`` is the
# wrapper's await of the tool and contains ``mcp_thread_wait`` (queue wait for a worker thread of
# a sync tool) and the in-thread phases ``mcp_auth_bind`` (second token validation), ``mcp_quota``
# (monthly call cap), ``mcp_tool_body`` and ``mcp_usage_write`` (the durable usage counter).
# ``mcp_serialize`` runs from the tool's return to the response start (result conversion, output
# validation, JSON-RPC encode); ``mcp_response_write`` is the awaits of the response sends. The
# access line is written when the response headers arrive, before the body is sent, so this field
# there covers the header send only; the complete write time of a tool call is
# ``response_write_ms`` on the ``mcp_response_sent`` line (``rivus.entry.mcp.response_timing``).
SEC_MCP_VERIFY: Final[str] = "mcp_verify"
SEC_MCP_ARGS: Final[str] = "mcp_args"
SEC_MCP_TOOL_AWAIT: Final[str] = "mcp_tool_await"
SEC_MCP_THREAD_WAIT: Final[str] = "mcp_thread_wait"
SEC_MCP_AUTH_BIND: Final[str] = "mcp_auth_bind"
SEC_MCP_QUOTA: Final[str] = "mcp_quota"
SEC_MCP_TOOL_BODY: Final[str] = "mcp_tool_body"
SEC_MCP_USAGE_WRITE: Final[str] = "mcp_usage_write"
SEC_MCP_SERIALIZE: Final[str] = "mcp_serialize"
SEC_MCP_RESPONSE_WRITE: Final[str] = "mcp_response_write"

# MCP ``list_backtests``. ``bl_jobs`` and ``bl_batches`` (above) are the two reads; ``lb_rows`` is
# the typed rows, their sort, filter and page; ``lb_envelope`` is the row dicts and the envelope.
SEC_LB_ROWS: Final[str] = "lb_rows"
SEC_LB_ENVELOPE: Final[str] = "lb_envelope"

# MCP ``get_backtest_job``. Sequential and disjoint; ``gj_queue`` (a non-terminal job only) holds
# the four ``bq_*`` Azure Batch reads, which are sequential inside it.
SEC_GJ_LOAD: Final[str] = "gj_load"  # owned job read and the result-key resolution
SEC_GJ_ENTRY: Final[str] = "gj_entry"  # the list-shaped entry of the job
SEC_GJ_COST: Final[str] = "gj_cost"  # the billing-ledger compute cost
SEC_GJ_QUEUE: Final[str] = "gj_queue"  # the live queue view
SEC_GJ_ENVELOPE: Final[str] = "gj_envelope"  # tenant redaction and the envelope
SEC_BQ_MAPPING: Final[str] = "bq_mapping"  # worker backend build and the Batch mapping read
SEC_BQ_TASK: Final[str] = "bq_task"  # Azure Batch get_task
SEC_BQ_JOB: Final[str] = "bq_job"  # Azure Batch get_job (a queued task only)
SEC_BQ_PENDING: Final[str] = "bq_pending"  # the pool's pending count (a cache miss lists Batch)

# MCP ``research_symbol_enrichment``: the vendor fan-out, then the adapter availability read.
SEC_RE_ENRICH: Final[str] = "re_enrich"
SEC_RE_ADAPTERS: Final[str] = "re_adapters"

SECTIONS: Final[frozenset[str]] = frozenset(
    {
        SEC_DS_FANOUT,
        SEC_DS_ENGINE_STATUS,
        SEC_DS_CAMPAIGNS,
        SEC_DS_BOTS,
        SEC_DS_WORLDVIEW_IDS,
        SEC_DS_HIDDEN,
        SEC_DS_ALPHA_ROWS,
        SEC_DS_STRATEGY_ROWS,
        SEC_DS_BACKTESTS,
        SEC_DS_ML_JOBS,
        SEC_DS_ENGINE_DERIVE,
        SEC_DS_NEEDS_YOU,
        SEC_DS_RESEARCH,
        SEC_DS_HOME_SECTIONS,
        SEC_DS_RUNNING_JOBS,
        SEC_LP_STORE,
        SEC_LP_BUILD,
        SEC_LP_ENCODE,
        SEC_LL_WORKER,
        SEC_MJ_COLLECT,
        SEC_MJ_ACTIVE_REFRESH,
        SEC_MJ_SUMMARIZE,
        SEC_MJ_TRAY,
        SEC_MJ_ENCODE,
        SEC_EC_EXECUTOR_WAIT,
        SEC_EC_JOB,
        SEC_EC_CURVE,
        SEC_EC_POSITIONS,
        SEC_EC_FILLS,
        SEC_EC_BUILD,
        SEC_EC_ENCODE,
        SEC_JL_BUILD,
        SEC_JL_COLLECT,
        SEC_JL_VIEWS,
        SEC_JL_NORMALISE,
        SEC_JL_RENDER,
        SEC_UC_VALIDATE,
        SEC_UC_PERSIST,
        SEC_BC_RESOLVE,
        SEC_BC_LISTING,
        SEC_BC_BOUNDS,
        SEC_WV_RECORDS,
        SEC_WV_ALPHA_COUNT,
        SEC_WV_MODEL_INDEX,
        SEC_WV_STRATEGY_COUNT,
        SEC_WV_BUILD,
        SEC_RC_EXECUTOR_WAIT,
        SEC_RC_HEADS,
        SEC_RC_EVIDENCE,
        SEC_RC_PARAMS_MERGE,
        SEC_RC_LIFECYCLE,
        SEC_RC_BUILD,
        SEC_LS_WORLDVIEW,
        SEC_LS_BACKTEST_ROWS,
        SEC_LS_RECORDS,
        SEC_LS_ENGINES,
        SEC_LS_PAYLOADS,
        SEC_LS_ENVELOPE,
        SEC_LC_SCAN,
        SEC_LC_HYDRATE,
        SEC_LC_ARCHIVED,
        SEC_LC_STORED_DETAILS,
        SEC_LC_ML_PROPOSALS,
        SEC_LC_BUILDS,
        SEC_BT_AUTH,
        SEC_BT_WORLDVIEW_LOAD,
        SEC_BT_CAMPAIGN_LOAD,
        SEC_BT_DATE_PARSE,
        SEC_BT_PREFLIGHT,
        SEC_BT_MEMORY_PROFILE,
        SEC_BT_BUDGET_GATE,
        SEC_BT_STRATEGY_DISPATCHABLE,
        SEC_BT_SUBMIT,
        SEC_BT_SUBMIT_REGISTRY,
        SEC_BT_SUBMIT_NORMALIZE,
        SEC_BT_SUBMIT_DEDUP,
        SEC_BT_SUBMIT_JOB_RECORD,
        SEC_BT_SUBMIT_ADMIT,
        SEC_BT_SUBMIT_DISPATCH,
        SEC_BT_SUBMIT_VIEW,
        SEC_BT_RESPONSE_BUILD,
        SEC_BT_JOB_ROW_WRITE,
        SEC_BT_CACHE_INVALIDATE,
        SEC_WS_OWNER,
        SEC_WS_HOOKS,
        SEC_WS_REGISTRY_CREATE,
        SEC_WS_DUP_CHECK,
        SEC_WS_PREPARE,
        SEC_WS_POOL_CHECK,
        SEC_WS_CLAIM,
        SEC_WS_CREATE_JOB,
        SEC_WS_CREATE_TASK,
        SEC_WS_TERMINATE_UPDATE,
        SEC_WS_GET_TASK,
        SEC_WS_CONFIRM_TASK,
        SEC_WS_GET_NODE,
        SEC_WS_FAILURE_OUTPUT,
        SEC_DX_AUTH,
        SEC_DX_CAMPAIGN_READ,
        SEC_DX_SOURCE_REFS,
        SEC_DX_WORLDVIEW,
        SEC_DX_PREPARE,
        SEC_DX_FACTS,
        SEC_DX_PREFLIGHT,
        SEC_DX_STAMP,
        SEC_DX_EVENT,
        SEC_BL_OWNER_READ,
        SEC_BL_WORKER_FETCH,
        SEC_BA_TARGET,
        SEC_BA_READ,
        SEC_BA_ENVELOPE,
        SEC_SC_ENTRIES,
        SEC_SC_UNIVERSE,
        SEC_SC_COMPUTE,
        SEC_SC_BADGES,
        SEC_BL_BUILD,
        SEC_BL_JOBS,
        SEC_BL_BATCHES,
        SEC_BL_RENDER,
        SEC_BL_ENCODE,
        SEC_MC_INDEX,
        SEC_MC_METAS,
        SEC_MC_PROPOSALS,
        SEC_MC_ROWS,
        SEC_MC_ENCODE,
        SEC_SS_PROJECTION,
        SEC_SS_WORKER,
        SEC_ST_RESOLVE,
        SEC_ST_VARIANT,
        SEC_ST_LAUNCH,
        SEC_ST_LIFECYCLE,
        SEC_ST_IDENTITY,
        SEC_MCP_VERIFY,
        SEC_MCP_ARGS,
        SEC_MCP_TOOL_AWAIT,
        SEC_MCP_THREAD_WAIT,
        SEC_MCP_AUTH_BIND,
        SEC_MCP_QUOTA,
        SEC_MCP_TOOL_BODY,
        SEC_MCP_USAGE_WRITE,
        SEC_MCP_SERIALIZE,
        SEC_MCP_RESPONSE_WRITE,
        SEC_LB_ROWS,
        SEC_LB_ENVELOPE,
        SEC_GJ_LOAD,
        SEC_GJ_ENTRY,
        SEC_GJ_COST,
        SEC_GJ_QUEUE,
        SEC_GJ_ENVELOPE,
        SEC_BQ_MAPPING,
        SEC_BQ_TASK,
        SEC_BQ_JOB,
        SEC_BQ_PENDING,
        SEC_RE_ENRICH,
        SEC_RE_ADAPTERS,
    }
)

FLAG_WV_ALPHA_CACHE_MISS: Final[str] = "wv_alpha_cache_miss"

# POST /api/backtests: 1 when the request waited for the worker to accept the dispatch
# (``BacktestDispatchMode.CONFIRMED``), 0 when it answered once the job was admitted.
FLAG_BT_DISPATCH_CONFIRMED: Final[str] = "bt_dispatch_confirmed"

FLAGS: Final[frozenset[str]] = frozenset({FLAG_WV_ALPHA_CACHE_MISS, FLAG_BT_DISPATCH_CONFIRMED})
