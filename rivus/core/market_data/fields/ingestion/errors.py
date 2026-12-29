"""Ingestion-job error vocabulary.

``CredentialsNotConfiguredError`` is raised by a real vendor HTTP client when
its credential env var is absent. Jobs fail loudly on it rather than silently
skipping — there is no fixture/live fallback (jobs carry the
point-in-time burden and must fail loud without credentials/fixtures).

:class:`SourceCannotServeInstrumentError` is a recorded per-instrument
disposition, not a failure — see its own docstring and
:func:`~rivus.application.market_data.fields.ingestion.executor.run_ingestion_plan` for
the exact, doubly-guarded scope of that exemption and for how rate limits
(deferred) and other source failures (isolated, then
:class:`IngestionSourcesFailedError`) are handled.
:class:`MultiInstrumentCannotServeError` is the fail-loud guard for a cannot-serve
naming an instrument outside its batch.
"""

from __future__ import annotations

from pathlib import Path

from rivus.core.market_data.errors.code import stored_class_name
from rivus.core.market_data.fields.ingestion.constant import SEC_XBRL_USER_AGENT_ENV


class FmpPayloadInvalidError(ValueError):
    """The FMP earnings-call transcript response is not a list of transcript entries.

    A vendor data failure, not a caller bug. It stays a ``ValueError``, as the raise it replaces.
    """


class FollowedMarketsFileCorruptError(Exception):
    """The owner's followed-markets file cannot be read as a set of instruments."""

    def __init__(self, path: Path, reason: str) -> None:
        self.path = path
        self.reason = reason
        super().__init__(
            f"The followed-markets file {path} is corrupt: {reason}. "
            "Delete it only after checking which instruments the owner engine follows; the "
            "owner rewrites it at its next start."
        )


class HistoryStartFileCorruptError(Exception):
    """The field's stored history-start file is not a valid start record."""

    def __init__(self, path: Path, reason: str) -> None:
        self.path = path
        self.reason = reason
        super().__init__(
            f"The stored history-start file {path} is corrupt: {reason}. "
            "Delete it only after checking the field's vouched start; the next seeded launch "
            "claims it again."
        )


class CredentialsNotConfiguredError(RuntimeError):
    """A vendor HTTP client was invoked without its required credentials.

    Carries the vendor name and the missing env-var name so the operator knows
    exactly which credential to configure.
    """

    def __init__(self, vendor: str, env_var: str) -> None:
        self.vendor = vendor
        self.env_var = env_var
        super().__init__(
            f"{vendor} credentials not configured: set the {env_var} environment "
            f"variable to run the {vendor} ingestion job against the live vendor API. "
            "No fixture/synthetic fallback exists in production paths."
        )


class SecUserAgentNotConfiguredError(RuntimeError):
    """The SEC EDGAR client was invoked without a real declared contact User-Agent.

    SEC EDGAR's fair-access policy REQUIRES every automated caller to declare a
    real contact User-Agent (a company/name plus an admin email). This is a
    required request header, not an API credential — so it is a distinct failure
    from :class:`CredentialsNotConfiguredError`. A silent fallback default would
    violate SEC policy without the operator knowing, which the charter forbids,
    so the real client fails loudly here when the env var is unset or still holds
    a placeholder value.

    Carries the env-var name and the rejected value (or ``None``) so the operator
    knows exactly what to set.
    """

    def __init__(self, env_var: str, value: str | None) -> None:
        self.env_var = env_var
        self.value = value
        detail = "is unset" if not value else f"looks like a placeholder ({value!r})"
        super().__init__(
            f"SEC EDGAR contact User-Agent {detail}: set the {env_var} environment "
            "variable to a real contact string (e.g. 'Your Company name "
            "admin@yourcompany.com') per SEC's fair-access policy. No fallback/"
            "placeholder default is permitted in production paths."
        )


# A declared contact User-Agent must carry a real admin email (SEC's guidance is
# a company/name plus an admin email). We reject values with no ``@`` and values
# carrying obvious placeholder markers — an un-emailed or example contact is not
# SEC-compliant and would get the caller rate-limited/blocked, so failing loud at
# construction is correct.
_PLACEHOLDER_UA_MARKERS: tuple[str, ...] = (
    "example.com",
    "example.org",
    "your-email",
    "your@",
    "youremail",
    "changeme",
    "placeholder",
    "to" + "do",
    "sample@",
)


def require_sec_contact(value: str | None) -> str:
    """Return a validated contact User-Agent or raise loudly (no fallback)."""
    stripped = (value or "").strip()
    if not stripped:
        # Pass the stripped (empty) value, not the raw one — a whitespace-only
        # input must report "is unset", not be misread as a non-empty
        # placeholder string by the error's `not value` check.
        raise SecUserAgentNotConfiguredError(env_var=SEC_XBRL_USER_AGENT_ENV, value=stripped)
    lowered = stripped.lower()
    has_contact_email = "@" in stripped and "." in stripped.split("@", 1)[1]
    is_placeholder = any(marker in lowered for marker in _PLACEHOLDER_UA_MARKERS)
    if not has_contact_email or is_placeholder:
        raise SecUserAgentNotConfiguredError(env_var=SEC_XBRL_USER_AGENT_ENV, value=stripped)
    return stripped


class BarBackfillError(RuntimeError):
    """A crypto bar-store entry ended with failed or aborted months.

    Never tolerated by the executor's failure ratio (``_PERSISTENT_ERRORS``): the planner lists
    ~480 swaps and skips all but 17, so a ratio tolerance would swallow several real failures.
    """


class HttpStatusError(ConnectionError):
    """A vendor answered with a non-2xx status that is a failure, not a coverage fact.

    A :class:`ConnectionError` subclass so every existing handler still sees it, but it
    carries ``http_status`` as a typed attribute that the executor logs on the failure
    event.
    The message is composed by the raiser and never logged by the executor.
    """

    def __init__(self, message: str, http_status: int) -> None:
        self.http_status = http_status
        super().__init__(message)


class StaleMethodologySeriesError(RuntimeError):
    """Observations were not appended: the stored series was built another way.

    Per-series, like a diverged one: it needs ``field_ingestion.cli rebuild-xbrl``, and every
    other series of the call was written.
    """

    def __init__(self, series: list[tuple[str, str]]) -> None:
        super().__init__(f"not appended, built under another methodology: {series}")


class FieldMethodologyStaleError(RuntimeError):
    """A declared field would be read from old-method series (``field:instrument``)."""

    def __init__(self, series: tuple[str, ...]) -> None:
        more = f" and {len(series) - 10} more" if len(series) > 10 else ""
        super().__init__(
            f"{len(series)} field series built by an older method are not served: "
            f"{', '.join(series[:10])}{more}. Rebuild them (xbrl: field_ingestion.cli "
            "rebuild-xbrl), or drop the field or instruments."
        )


class SourceCannotServeInstrumentError(RuntimeError):
    """A source DETERMINED (never guessed) it cannot serve one specific instrument.

    Raised by a source's own runner for a vendor-mapping fact: SEC
    EDGAR symbol ledger has no filer for this symbol; the ETF basket store
    holds no basket for this instrument (it is not an ETF, or has never been
    ingested); Tiingo's plan does not entitle fundamentals for this ticker (a
    fixed per-ticker entitlement the vendor states in its 400 body, unlike a
    request quota). It is NOT for a transient failure — a 429 or a vendor quota
    rejection DEFERS the source, and a timeout or malformed payload FAILS it
    (see ``run_ingestion_plan``); neither is recorded as an UNAVAILABLE row.

    Ingestion scope is catalog-wide, so without a way to say "not this one", the
    first unmapped symbol would kill every entry ordered after it, every run,
    forever. Catalog-wide that is a certainty, not a risk — ``us_equity_seed.csv``
    carries hundreds of symbols with no SEC ticker-map entry, and only four
    instruments have an ETF basket at all.

    ``client`` and ``instrument_id`` are typed attributes, not just message
    text: ``run_ingestion_plan`` reads them to write the recorded ``UNAVAILABLE``
    disposition and the structured log event.
    """

    def __init__(self, client: str, instrument_id: str, reason: str) -> None:
        self.client = client
        self.instrument_id = instrument_id
        self.reason = reason
        super().__init__(
            f"Ingestion source {client!r} cannot serve instrument {instrument_id!r}: {reason}. "
            "Recording an UNAVAILABLE disposition for this instrument and continuing; this "
            "is a vendor-coverage fact, not a transient failure."
        )


class SourceLeftNamesOutError(RuntimeError):
    """A job could not serve every requested name over its window; the others were processed."""


class MultiInstrumentCannotServeError(RuntimeError):
    """A MULTI-instrument entry raised :class:`SourceCannotServeInstrumentError` for an
    instrument that is not in the entry.

    A named member of a batch is recorded ``UNAVAILABLE`` and the batch re-runs without it.
    An id outside the batch cannot be recorded against anything planned, so the run fails
    loud instead of dropping instruments with no disposition.
    """

    def __init__(self, client: str, instruments: tuple[str, ...], instrument_id: str) -> None:
        self.client = client
        self.instruments = instruments
        self.instrument_id = instrument_id
        super().__init__(
            f"Source {client!r} raised SourceCannotServeInstrumentError for "
            f"{instrument_id!r} from an entry spanning {len(instruments)} instruments "
            f"({list(instruments)!r}), which is not one of them, so no disposition can be "
            "recorded against a planned instrument. Failing the run instead."
        )


class EmptyIngestionRunError(RuntimeError):
    """An ingestion run finished without a single (field, instrument) observation.

    Either the plan resolved no entries (e.g. the coverage declaration matched
    no catalog instruments — an unseeded catalog) or every entry was skipped
    as cannot-serve. Both mean the scheduled job ingested nothing, which must
    read as a failed run, never as a successful exit 0.
    """

    def __init__(self, entry_count: int, sources_run: int) -> None:
        self.entry_count = entry_count
        self.sources_run = sources_run
        super().__init__(
            f"Field ingestion run wrote no observations: {entry_count} planned entries, "
            f"{sources_run} source runs completed. An empty run is a failure, not a success "
            "— check the catalog's instrument coverage and each source's dispositions."
        )


class IngestionSourcesFailedError(RuntimeError):
    """One or more sources genuinely FAILED during an ingestion run.

    Raised after every other source has run (sources are isolated from each
    other), so the job still exits non-zero. Each failure's class and raising frame
    were already logged as a ``field_ingestion_source_failed`` event when it happened.
    """

    def __init__(self, failed_clients: tuple[str, ...]) -> None:
        self.failed_clients = failed_clients
        super().__init__(
            f"Field ingestion sources failed: {list(failed_clients)!r}. Every other source "
            "still ran; see the field_ingestion_source_failed events for each error class "
            "and raising frame."
        )


class IngestionPassesFailedError(RuntimeError):
    """One or more passes of a field-ingestion run failed.

    The scoped and unscoped passes are independent: each runs even when the other
    raised, and every collected failure (a pass exception, or
    :class:`IngestionSourcesFailedError` for FAILED sources) is carried here and
    raised after both, so the job exits non-zero. Each failure was already logged.
    """

    def __init__(self, failures: tuple[Exception, ...]) -> None:
        self.failures = failures
        super().__init__(
            "Field ingestion run failed (both passes ran): "
            + "; ".join(f"{stored_class_name(f)}: {f}" for f in failures)
        )


class IngestionPassFailedError(RuntimeError):
    """A field-ingestion pass raised: the captured class name and redacted message of the cause."""

    def __init__(self, pass_name: str, error_type: str, summary: str) -> None:
        self.pass_name = pass_name
        self.cause_type = error_type
        super().__init__(f"{pass_name} pass {error_type}: {summary}")


class UnusableConstituentSharesError(RuntimeError):
    """A served basket has resolved constituents with no usable share count.

    Unresolved CUSIPs cannot reach this failure — they raise ``KeyError`` at the
    EDGAR parse boundary (``nport_edgar_client``) and never land in the store.
    The only cause of ``shares is None`` at the store-read boundary is a resolved
    constituent whose N-PORT row reported only ``pctVal`` (no ``<balance>``),
    which cannot contribute a ``shares_i * close_i`` term. Computing a premium
    from the subset that does have shares would be synthetic data, so the job
    fails loudly for that ETF/date instead of returning a partial basket.

    Carries the ETF id and the count of constituents missing ``<balance>``.
    """

    def __init__(self, etf_id: str, missing: int, total: int) -> None:
        self.etf_id = etf_id
        self.missing = missing
        self.total = total
        super().__init__(
            f"ETF {etf_id!r} basket has {missing} of {total} resolved constituents with "
            "no <balance> reported (N-PORT pctVal-only rows). A share-based IOPV cannot "
            "include them; refusing to compute a partial-basket premium (synthetic data)."
        )


class EtfPremiumScaleUnavailableError(RuntimeError):
    """N-PORT holdings data lacks the scale factor a correct ETF premium needs.

    The absolute per-ETF-share premium formula divides a basket value by the ETF
    shares-outstanding-per-creation-unit. N-PORT ``<balance>`` is the FUND-WIDE
    holding, and N-PORT holdings filings carry no fund-level ETF
    shares-outstanding figure, so a per-share IOPV cannot be scaled correctly
    from N-PORT data alone. Emitting a premium anyway would be
    order-of-magnitude wrong (it collapses to ~ -1). The job fails loudly rather
    than write synthetic data. See
    ``basket_client_source`` module docstring and docs/data/catalog.md.
    """

    def __init__(self, etf_id: str) -> None:
        self.etf_id = etf_id
        super().__init__(
            f"Cannot compute a correct etf_premium for {etf_id!r} from N-PORT holdings: "
            "the ETF shares-outstanding scale factor is not available (N-PORT <balance> is "
            "fund-wide and holdings filings carry no fund-level ETF shares outstanding). "
            "Refusing to emit an order-of-magnitude-wrong premium. Provide an ETF "
            "shares-outstanding feed or redefine the field as composition-anchored "
            "tracking difference (phase-4 follow-up; see docs/data/catalog.md)."
        )


class FilingEventFeedUnavailableError(RuntimeError):
    """EDGAR's daily filing index could not be read or parsed.

    Carries no partial answer. The planner treats it as "no filing triggers today": the
    sources that wait on filings are then due only by their declared safety sweep, and
    ``field_ingestion_filing_feed_unavailable`` is logged. It is never swallowed into a
    "sweep everything" plan.
    """


class IngestionStarvationError(RuntimeError):
    """A due instrument went unserved past its source's age bound.

    Raised after every pass has run, from entries the run budget left unserved whose age
    exceeds ``safety_sweep_days`` plus ``FIELD_INGESTION_STARVATION_SLACK_DAYS``. A
    truncation inside the bound is not an error (the job exits 0); this one is the page,
    because a field older than its declared staleness bound stops engines from starting.
    """

    def __init__(self, starved_by_source: dict[str, int]) -> None:
        self.starved_by_source = starved_by_source
        super().__init__(
            f"Field ingestion starved past the age bound: {starved_by_source!r} unserved due "
            "entries per source are older than their refresh period plus the slack. The run "
            "budget cannot cover the due work; reduce the plan or fan out."
        )


class SportsBarIngestFailedError(RuntimeError):
    """A ``sports-game-bars`` entry named games that produced no bar object.

    Every game is named explicitly, so every drop is a real error: isolated (FAILED) by the
    executor like any ``RuntimeError``; the message names slugs and typed reasons only.
    """


class NbaScheduleRequestError(ValueError):
    """An ``nba-schedule`` request names no season or a malformed ``SEASON[=GAMES_JSON_PATH]``."""


class UnmarkedInstrumentsError(RuntimeError):
    """A bar request named instruments and none carries the source's ingest mark.

    Raised instead of a silent no-op so an operator typing ids that are not marked sees why
    nothing was fetched.
    """


class StaleIngestMarkError(RuntimeError):
    """Too many ingest marks name instruments the source's coverage no longer admits.

    An instrument is stale when it is missing from the catalog, delisted, or no longer in the
    source's asset class. One stale mark is skipped and reported (Standing Order 13); this is
    raised only when the stale share exceeds ``SKIP_FRACTION_LIMIT``, so the operator must fix
    the marks.
    """
