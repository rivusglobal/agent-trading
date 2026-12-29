"""``BacktestResultStore``: Postgres single source of truth for backtest stats.

A mandatory ``PostgresBackend`` (no filesystem/JSON fallback) with ``s3_bucket`` for the
300 KiB overflow path.

- ``pk``: the OWNING user's ``encode_user_id_for_pk(user_id)``. There is no user-less
  partition; the caller picks it with ``get_backtest_result_store(user_id=...)`` (required,
  non-empty), which keeps one tenant's runs out of another's list.
- ``sk``: ``backtest-results/{strategy_id}/{ts}/{digest}``. ``ts`` is ``YYYYMMDD_HHMMSS``
  with an optional ``_<6 hex>`` and sorts ascending (newest-first by reversing). ``digest`` is
  a ``sha256(result_key)`` prefix, so same-second distinct results never overwrite and a
  same-job rewrite does. 3-segment rows without a digest remain readable (``get`` falls back
  to a ``result_key`` scan).
- payload: the ``summary_data`` dict plus ``result_key``, ``strategy_id``, ``ts``,
  ``written_at``. Large blobs (trades, round trips, timeline, alpha-timeseries parquet) stay
  in object storage keyed by ``result_key``.
- a payload over the inline row limit keeps its identity and small metrics in the row and moves its
  largest non-identity fields (lists and mappings first) to
  ``{result_key}/summary_detail-<sha256>.json``; reads join them back. A scoped Batch store has no
  overflow, but may write artifacts under its own result prefix.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from collections.abc import Mapping, MutableMapping, Sequence
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Optional
from urllib.parse import unquote

from rivus.core.backtesting.reproducibility.stamp_attachment import attach_stamp_or_marker
from rivus.core.contracts.rivus_constant import OVERFLOW_THRESHOLD_BYTES
from rivus.core.infra.storage.json_value import JsonValue
from rivus.core.infra.storage.row_adapter import (
    StoredRow,
    backend_owner_pk,
    is_nested_container,
    stored_object,
    stored_text,
)
from rivus.core.infra.storage.types import PrefixRow, TextPrefilter
from rivus.core.infra.storage.user_partition import decode_user_id_from_pk
from rivus.core.market_data.fields.projecting_backend import FieldProjectingBackend
from rivus.core.market_data.fields.projection import FieldProjection
from rivus.core.market_data.paths import get_storage_backend

if TYPE_CHECKING:
    from rivus.core.backtesting.reproducibility.stamp import ReproducibilityStamp
    from rivus.core.backtesting.reproducibility.types import UnstampedMarker
    from rivus.core.infra.storage.store import StorageBackend

logger = logging.getLogger(__name__)

# Sort-key namespace for backtest result stats. Hyphenated (not underscore) so
# it never collides with the ``backtest_results/`` storage-blob prefix on S3.
_SK_PREFIX = "backtest-results"
# The 12-hex digest segment ``_sk`` appends; a ``ts`` segment can never match it.
_DIGEST_RE = re.compile(r"[0-9a-f]{12}")
# The two fields that locate a summary by ``result_key`` prefix; nothing else is read to find it.
_RESULT_KEY_PROJECTION = FieldProjection(fields=("result_key", "ts"))
# Row field holding the sha256 of the detail artifact.
_DETAIL_FIELD = "summary_detail_sha256"
_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_PLACEHOLDER_DIGEST = "0" * 64
_MAX_UNQUOTE_ROUNDS = 3
# Identity and routing fields that must always remain inline in the Postgres row.
_REQUIRED_INLINE_FIELDS = frozenset(
    {"result_key", "strategy_id", "strategy", "ts", "written_at", "user_id"}
)


def _row_bytes(value: object) -> int:
    """``value``'s size as the backend serializes a row."""
    return len(json.dumps(value, indent=2, default=str).encode("utf-8"))


def _owner_segments(owner_pk: str) -> frozenset[str]:
    """Owner forms permitted as segment 1 of a detail key (matches ``job_blob_policy``)."""
    return frozenset({owner_pk, decode_user_id_from_pk(owner_pk)})


def _path_is_safe(path: str) -> bool:
    """No empty / '.' / '..' segment, backslash, encoded slash, or control char at any
    percent-decoding depth (mirrors ``overflow/ref.py::_path_is_safe``)."""
    current = path
    for _ in range(_MAX_UNQUOTE_ROUNDS + 1):
        if "\\" in current or current.startswith("/"):
            return False
        if any(ord(ch) < 32 or ord(ch) == 127 for ch in current):
            return False
        for segment in current.split("/"):
            if segment in ("", ".", ".."):
                return False
        decoded = unquote(current)
        if decoded == current:
            return True
        if decoded.count("/") != current.count("/"):
            return False
        current = decoded
    return False


def _detail_key(result_key: object, digest: object, *, owner_pk: str | None) -> str:
    if not owner_pk or "/" in owner_pk or not _path_is_safe(owner_pk):
        raise ValueError(
            "BacktestResultStore requires a valid owner_pk to read or write summary detail "
            "artifacts"
        )
    text_key = stored_text(result_key)
    if text_key is None:
        raise TypeError(f"backtest summary result_key must be a string, got {result_key!r}")
    normalized = text_key.rstrip("/")
    if not normalized or not _path_is_safe(normalized):
        raise ValueError(f"unsafe backtest summary result_key {result_key!r}")
    parts = normalized.split("/")
    if len(parts) < 3 or parts[0] != "backtest_results":
        raise ValueError(f"unsafe backtest summary result_key {result_key!r}")
    if parts[1] not in _owner_segments(owner_pk):
        raise ValueError(
            f"backtest summary result_key {result_key!r} does not belong to owner {owner_pk!r}"
        )
    text_digest = stored_text(digest)
    if text_digest is None or not _SHA256_RE.fullmatch(text_digest):
        raise ValueError(f"invalid {_DETAIL_FIELD} {digest!r}")
    return f"{normalized}/summary_detail-{text_digest}.json"


class BacktestResultStore:
    """Postgres-backed store for backtest result stats."""

    def __init__(self, backend: StorageBackend, *, owner_pk: str | None = None) -> None:
        if backend is None:
            raise ValueError(
                "BacktestResultStore requires a PostgresBackend — there is no "
                "filesystem/JSON fallback."
            )
        backend_pk = backend_owner_pk(backend)
        if owner_pk is not None and backend_pk is not None and owner_pk != backend_pk:
            raise ValueError(
                f"BacktestResultStore owner_pk {owner_pk!r} does not match backend partition "
                f"{backend_pk!r}"
            )
        self._backend = backend
        self._owner_pk: str | None = owner_pk if owner_pk is not None else backend_pk

    @staticmethod
    def _sk(strategy_id: str, ts: str, result_key: str) -> str:
        digest = hashlib.sha256(result_key.encode()).hexdigest()[:12]
        return f"{_SK_PREFIX}/{strategy_id}/{ts}/{digest}"

    @staticmethod
    def _strategy_and_ts(sk: str) -> tuple[str, str]:
        """``(strategy_id, ts)`` of ``backtest-results/{strategy_id}/{ts}[/{digest}]``.

        The digest is exactly 12 hex characters and a ``ts`` (``YYYYMMDD_HHMMSS[_<6 hex>]``) never
        is,
        so the trailing segments are told apart without assuming ``strategy_id`` has no ``/``.
        """
        parts = sk.split("/")
        end = -2 if len(parts) > 3 and _DIGEST_RE.fullmatch(parts[-1]) else -1
        strategy_id = "/".join(parts[1:end])
        if parts[0] != _SK_PREFIX or not strategy_id or len(parts) < 3:
            raise ValueError(f"unexpected backtest-results sort key {sk!r}")
        return strategy_id, parts[end]

    @staticmethod
    def _stored_time(moment: Optional[datetime]) -> Optional[str]:
        """``moment`` in the text form rows store ``updated_at`` in, so the strings order as
        the times do."""
        if moment is None:
            return None
        if moment.utcoffset() is None:
            raise ValueError("written_since must be timezone-aware")
        return moment.astimezone(timezone.utc).isoformat()

    @staticmethod
    def _ts_from_result_key(result_key: str) -> str:
        """Return the trailing ``YYYYMMDD_HHMMSS[_<hex>]`` segment of a result_key."""
        return result_key.rstrip("/").rsplit("/", 1)[-1]

    def put(self, summary: Mapping[str, object]) -> None:
        """Persist one backtest summary."""
        result_key = summary.get("result_key")
        if not result_key:
            raise ValueError("BacktestResultStore.put requires summary['result_key'] to be set")
        strategy_id = summary.get("strategy_id") or summary.get("strategy")
        if not strategy_id:
            raise ValueError(
                "BacktestResultStore.put requires summary['strategy_id'] or "
                "summary['strategy'] to be set"
            )
        ts = summary.get("ts") or self._ts_from_result_key(str(result_key))

        payload = dict(summary)
        payload["result_key"] = str(result_key)
        payload["strategy_id"] = str(strategy_id)
        payload["ts"] = str(ts)
        payload.setdefault("written_at", datetime.now(timezone.utc).isoformat())

        sk = self._sk(str(strategy_id), str(ts), str(result_key))
        # The summary is child-written: only this store may point a row at a detail artifact.
        payload.pop(_DETAIL_FIELD, None)
        self._check_scoped_result_key_owner(str(result_key))
        self._backend.write(sk, self._fit_row(payload))
        logger.info(
            "backtest_result_stored",
            extra={"strategy_id": strategy_id, "ts": ts, "result_key": result_key},
        )

    def _check_scoped_result_key_owner(self, result_key: str) -> None:
        """Refuse a scoped ``backtest_results/{owner}/...`` key that names another tenant."""
        if self._owner_pk is None:
            return
        normalized = result_key.rstrip("/")
        parts = normalized.split("/")
        if len(parts) >= 4 and parts[0] == "backtest_results":
            if not _path_is_safe(normalized):
                raise ValueError(f"unsafe backtest summary result_key {result_key!r}")
            if parts[1] not in _owner_segments(self._owner_pk):
                raise ValueError(
                    f"backtest summary result_key {result_key!r} does not belong to owner "
                    f"{self._owner_pk!r}"
                )

    def _fit_row(self, payload: dict[str, object]) -> dict[str, object]:
        """``payload``, or its inline-sized row after writing the rest to the detail artifact."""
        if _row_bytes(payload) <= OVERFLOW_THRESHOLD_BYTES:
            return payload
        row = dict(payload)
        row[_DETAIL_FIELD] = _PLACEHOLDER_DIGEST
        detail: dict[str, object] = {}
        nested = [
            k
            for k, v in row.items()
            if k not in _REQUIRED_INLINE_FIELDS and k != _DETAIL_FIELD and is_nested_container(v)
        ]
        scalars = [
            k
            for k in row
            if k not in _REQUIRED_INLINE_FIELDS and k != _DETAIL_FIELD and k not in nested
        ]
        for pool in (nested, scalars):
            if _row_bytes(row) <= OVERFLOW_THRESHOLD_BYTES:
                break
            for field in sorted(pool, key=lambda k: _row_bytes(row[k]), reverse=True):
                detail[field] = row.pop(field)
                if _row_bytes(row) <= OVERFLOW_THRESHOLD_BYTES:
                    break
        if not detail or _row_bytes(row) > OVERFLOW_THRESHOLD_BYTES:
            return payload
        body = json.dumps(detail, default=str).encode("utf-8")
        digest = hashlib.sha256(body).hexdigest()
        detail_key = _detail_key(row["result_key"], digest, owner_pk=self._owner_pk)
        artifact_backend = get_storage_backend()
        artifact_backend.write_bytes(detail_key, body)
        row[_DETAIL_FIELD] = digest
        return row

    def _joined(self, row: dict[str, JsonValue], *, sk: str) -> dict[str, JsonValue]:
        """``row`` with its detail artifact's fields, if it has one.

        Validates the owner binding, path safety, row ``sk`` digest, and SHA-256 digest so a
        forged or tampered row cannot redirect reads or substitute detail bytes.
        """
        digest = row.get(_DETAIL_FIELD)
        if digest is None:
            return row
        key = _detail_key(row.get("result_key"), digest, owner_pk=self._owner_pk)
        rk_text = stored_text(row.get("result_key"))
        expected_sk_digest = hashlib.sha256((rk_text or "").encode()).hexdigest()[:12]
        sk_parts = sk.split("/")
        if len(sk_parts) < 4 or sk_parts[-1] != expected_sk_digest:
            raise ValueError(f"backtest summary row {sk!r} is not bound to result_key {rk_text!r}")
        artifact_backend = get_storage_backend()
        body = artifact_backend.read_bytes(key)
        if hashlib.sha256(body).hexdigest() != digest:
            raise ValueError(f"backtest summary detail {key!r} does not match its row")
        parsed = stored_object(json.loads(body), key)
        if parsed is None:
            raise TypeError(f"backtest summary detail {key!r} must be a JSON object")
        joined: dict[str, JsonValue] = {**parsed, **row}
        del joined[_DETAIL_FIELD]
        return joined

    def put_stamped(
        self,
        summary: MutableMapping[str, object],
        stamp_or_marker: "ReproducibilityStamp | UnstampedMarker",
    ) -> None:
        """Persist ``summary`` with a ReproducibilityStamp or an explicit unstamped marker."""

        attach_stamp_or_marker(summary, stamp_or_marker)
        self.put(summary)

    @staticmethod
    def _parse_keyed_rows(rows: list[PrefixRow]) -> list[tuple[str, dict[str, JsonValue]]]:
        """Parse backend rows into ``(sk, payload)`` pairs."""
        out: list[tuple[str, dict[str, JsonValue]]] = []
        for row in rows:
            if row.get("content_type") != "json":
                continue
            content = stored_text(row.get("content"))
            if content is None:
                continue
            parsed = StoredRow.of(json.loads(content))
            if parsed is not None:
                out.append((row["key"], dict(parsed.fields)))
        return out

    @staticmethod
    def _parse_rows(rows: list[PrefixRow]) -> list[dict[str, JsonValue]]:
        """Parse backend rows into summary payload dicts.

        A JSON decode error is corruption and propagates; non-JSON rows and non-dict payloads
        are skipped.
        """
        return [payload for _sk, payload in BacktestResultStore._parse_keyed_rows(rows)]

    def _all_rows(self) -> list[tuple[str, dict[str, JsonValue]]]:
        """Return every stored ``(sk, summary)`` under this partition."""
        return self._parse_keyed_rows(self._backend.query_prefix(f"{_SK_PREFIX}/"))

    def get(self, result_key: str) -> Optional[dict[str, JsonValue]]:
        """The summary whose ``result_key`` matches, or ``None``.

        For a three-segment ``backtest_results/{strategy_id}/{ts}`` key a direct read is
        tried (trusted only if its ``result_key`` matches, since job subdirs can also have
        three segments); otherwise a partition prefix scan on ``result_key``, which also
        finds pre-digest rows.
        """
        if not result_key:
            return None

        segments = result_key.rstrip("/").split("/")
        # Fast path: try a direct read on the derivable sort key.
        if len(segments) == 3 and segments[0] == "backtest_results":
            direct_sk = self._sk(segments[1], segments[2], result_key)
            direct_row = StoredRow.of(self._backend.read(direct_sk))
            if direct_row is not None and direct_row.fields.get("result_key") == result_key:
                return self._joined(dict(direct_row.fields), sk=direct_sk)

        # Fallback (job-scoped subdir, or direct-read miss): scan and match.
        for sk, item in self._all_rows():
            if item.get("result_key") == result_key:
                return self._joined(item, sk=sk)
        return None

    def latest_for_result_prefix(
        self, result_key_prefix: str, *, written_since: Optional[datetime] = None
    ) -> Optional[dict[str, JsonValue]]:
        """Return the newest summary whose ``result_key`` starts with the prefix.

        Used by the worker reconciler, which knows only a job-scoped storage
        subdir (``backtest_results/{user_id/worldview_id/job_id}/``) and not the
        ``ts`` segment; ``None`` when none match. Passing ``written_since`` drops
        older rows (and their overflow blobs) inside the database before any blob
        hydration.
        """
        if not result_key_prefix:
            return None
        return self.latest_for_result_prefixes([result_key_prefix], written_since=written_since)[
            result_key_prefix
        ]

    def latest_for_result_prefixes(
        self, result_key_prefixes: Sequence[str], *, written_since: Optional[datetime] = None
    ) -> dict[str, Optional[dict[str, JsonValue]]]:
        """``{prefix: newest summary whose result_key starts with it, or None}``.

        Two statements for any number of prefixes (projected scan, then one batched body
        read). Newest is max ``(ts, sk)``. A non-JSON body is skipped; a failing body read
        raises; an empty prefix is refused.

        ``written_since`` (aware) is the caller's guarantee that no summary of these prefixes
        is older, so older rows (and their overflow blobs) are never read.
        """
        prefixes = list(dict.fromkeys(result_key_prefixes))
        if "" in prefixes:
            raise ValueError("latest_for_result_prefixes requires non-empty prefixes")
        if not prefixes:
            return {}
        scan_prefix = f"{_SK_PREFIX}/"
        heads: dict[str, dict[str, object]] = {}
        if isinstance(self._backend, FieldProjectingBackend):
            prefilter = TextPrefilter(tuple(prefixes), self._stored_time(written_since))
            for projected in self._backend.query_prefix_fields(
                scan_prefix, _RESULT_KEY_PROJECTION, text_contains=prefilter
            ):
                heads[projected["key"]] = projected["content"]
        else:
            for row in self._backend.query_prefix(scan_prefix):
                for parsed in self._parse_rows([row]):
                    heads[row["key"]] = _RESULT_KEY_PROJECTION.apply(parsed)
        winners: dict[str, tuple[str, str]] = {}
        for sk, head in heads.items():
            result_key = head.get("result_key")
            if not isinstance(result_key, str):
                continue
            rank = (str(head.get("ts", "")), sk)
            for prefix in prefixes:
                if result_key.startswith(prefix) and (
                    prefix not in winners or rank > winners[prefix]
                ):
                    winners[prefix] = rank
        bodies = self._backend.batch_read([sk for _ts, sk in winners.values()])
        latest: dict[str, Optional[dict[str, JsonValue]]] = {}
        for prefix in prefixes:
            win_sk = winners[prefix][1] if prefix in winners else None
            stored = StoredRow.of(bodies[win_sk]) if win_sk is not None else None
            latest[prefix] = (
                self._joined(dict(stored.fields), sk=win_sk)
                if stored is not None and win_sk is not None
                else None
            )
        return latest

    def _strategy_rows(self, strategy_id: str) -> list[tuple[str, dict[str, JsonValue]]]:
        """One strategy's ``(sk, row)`` pairs, newest-first by ``ts``, detail artifacts not read."""
        rows = self._backend.query_prefix(f"{_SK_PREFIX}/{strategy_id}/")
        items = self._parse_keyed_rows(rows)
        items.sort(key=lambda pair: str(pair[1].get("ts") or ""), reverse=True)
        return items

    def list_for_strategy(self, strategy_id: str) -> list[dict[str, JsonValue]]:
        """Return one strategy's summaries, newest-first by ``ts``."""
        return [self._joined(row, sk=sk) for sk, row in self._strategy_rows(strategy_id)]

    def latest_for_strategy(self, strategy_id: str) -> Optional[dict[str, JsonValue]]:
        """Return the newest summary for ``strategy_id``, or ``None``."""
        rows = self._strategy_rows(strategy_id)
        return self._joined(rows[0][1], sk=rows[0][0]) if rows else None

    def latest_per_strategy(
        self, *, covered_result_keys: frozenset[str] = frozenset()
    ) -> dict[str, dict[str, JsonValue]]:
        """``{strategy_id: newest_summary}`` across all strategies.

        Newest is chosen from sort keys alone (``backtest-results/{strategy_id}/{ts}[/
        {digest}]``, max ``(ts, sk)``), then one batched read whose errors propagate. A key
        of another shape is corruption and raises.
        """
        covered_digests = {
            hashlib.sha256(key.encode()).hexdigest()[:12] for key in covered_result_keys
        }
        newest: dict[str, tuple[str, str]] = {}
        for sk in self._backend.query_keys(f"{_SK_PREFIX}/"):
            strategy_id, ts = self._strategy_and_ts(sk)
            if strategy_id not in newest or (ts, sk) > newest[strategy_id]:
                newest[strategy_id] = (ts, sk)
        unread = {
            strategy_id: sk
            for strategy_id, (_ts, sk) in newest.items()
            if sk.rsplit("/", 1)[-1] not in covered_digests
        }
        bodies = self._backend.batch_read(list(unread.values()))
        latest: dict[str, dict[str, JsonValue]] = {}
        for strategy_id, sk in unread.items():
            stored = StoredRow.of(bodies[sk])
            if stored is not None:
                latest[strategy_id] = self._joined(dict(stored.fields), sk=sk)
        return latest
