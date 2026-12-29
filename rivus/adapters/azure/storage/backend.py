"""BlobStorageBackend: the Azure Blob ``StorageBackend``, same interface as
``S3StorageBackend``.
"""

from __future__ import annotations

import logging
import time
import uuid
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Iterable, List, Protocol, Tuple, runtime_checkable

from rivus.adapters.azure.storage.listing import list_blob_entries
from rivus.adapters.azure.storage.service_client import (
    get_blob_list_client,
    get_blob_service_client,
)
from rivus.core.contracts.rivus_constant import (
    BLOB_BLOCK_ID_DIGITS,
    BLOB_BLOCK_ID_MIN_LENGTH,
    BLOB_BLOCK_ID_TOKEN_LENGTH,
    BLOB_FULL_READ_MAX_ATTEMPTS,
    BLOB_SINGLE_PUT_MAX_BYTES,
    BLOB_STAGED_BLOCK_BYTES,
)
from rivus.core.infra.instrumentation.request_timing import charge_blob_meta, charge_blob_read
from rivus.core.infra.storage.base import (
    ABSENT_VERSION,
    ConditionalWriteBackend,
    LastModifiedBackend,
    RangeReadBackend,
    StorageBackend,
    StorageWriteConflictError,
)
from rivus.core.infra.storage.range_reads.errors import RangeReadVersionChangedError
from rivus.core.infra.storage.range_reads.types import RangeReadStat

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    # azure-storage-blob is optional off Azure; the real SDK types annotate the
    # boundary so mypy rejects a wrong belief about a return type (e.g. indexing a
    # BlobClient like a dict) instead of the test fake agreeing with it.
    from azure.core import MatchConditions
    from azure.storage.blob import (
        BlobClient,
        ContainerClient,
        StorageStreamDownloader,
    )


class ListedBlobPort(Protocol):
    """The two fields of a listed blob this backend reads."""

    @property
    def name(self) -> str: ...

    @property
    def last_modified(self) -> datetime: ...


class BlobContainerPort(Protocol):
    """The ``ContainerClient`` calls this backend makes. A real ``ContainerClient`` satisfies it;
    so does the scoped Batch task's route-backed client, which holds no storage identity."""

    def get_blob_client(self, blob: str) -> BlobClient: ...

    def download_blob(
        self,
        blob: str,
        offset: int | None = None,
        length: int | None = None,
        *,
        etag: str | None = None,
        match_condition: MatchConditions | None = None,
    ) -> StorageStreamDownloader[bytes]: ...

    def upload_blob(self, name: str, data: bytes, *, overwrite: bool) -> BlobClient: ...

    def delete_blob(self, blob: str) -> None: ...

    def list_blobs(self, name_starts_with: str) -> Iterable[ListedBlobPort]: ...


@runtime_checkable
class PrefetchContainerPort(Protocol):
    """Optional batch read-URL prefetch capability implemented by route-backed clients."""

    def prefetch_urls(self, names: Iterable[str]) -> None: ...


class BlobStorageBackend(StorageBackend):
    """Azure Blob Storage backend using azure-storage-blob."""

    def __init__(
        self,
        container: str,
        account_url: str,
        prefix: str = "",
        client: BlobContainerPort | None = None,
    ) -> None:
        self._container = container
        self._account_url = account_url.rstrip("/")
        self._prefix = prefix.rstrip("/") + "/" if prefix else ""
        self._client: BlobContainerPort | ContainerClient
        # An injected container client lists through its own ``list_blobs``.
        self._list_client = None if client is not None else get_blob_list_client(account_url)
        if client is not None:
            self._client = client
        else:
            # The process-wide client: one credential and one
            # connection pool per account, not one per backend instance.

            self._client = get_blob_service_client(account_url).get_container_client(container)

    @property
    def locator(self) -> str:
        return f"{self._account_url}/{self._container}/{self._prefix}"

    def _full_key(self, key: str) -> str:
        return f"{self._prefix}{key}"

    def prefetch_read_keys(self, keys: Iterable[str]) -> None:
        """Batch-prepare read access for ``keys`` when the container client supports it."""
        if isinstance(self._client, PrefetchContainerPort):
            self._client.prefetch_urls(self._full_key(key) for key in keys)

    def read_bytes(self, key: str) -> bytes:
        from azure.core.exceptions import ResourceNotFoundError

        full_key = self._full_key(key)
        started = time.perf_counter()
        fetched = 0
        try:
            data, _ = self._download_whole(full_key)
            fetched = len(data)
            return data
        except ResourceNotFoundError as e:
            raise FileNotFoundError(f"Blob key not found: {full_key}") from e
        finally:
            charge_blob_read(fetched, started)

    def _download_whole(self, full_key: str) -> Tuple[bytes, str]:
        """Download the blob, re-downloading when a concurrent writer replaces it mid-stream."""
        from azure.core.exceptions import ResourceModifiedError

        for attempt in range(BLOB_FULL_READ_MAX_ATTEMPTS):
            try:
                downloader = self._client.download_blob(full_key)
                data = downloader.readall()
                return data, str(downloader.properties.etag)
            except ResourceModifiedError:
                if attempt == BLOB_FULL_READ_MAX_ATTEMPTS - 1:
                    raise
                logger.warning(
                    "blob_read_modified_retry", extra={"key": full_key, "attempt": attempt}
                )
        raise AssertionError("unreachable: the last attempt returns or raises")

    def stat(self, key: str) -> RangeReadStat:
        """The blob's size and ETag in one properties call. Satisfies ``RangeReadBackend``."""
        from azure.core.exceptions import ResourceNotFoundError

        full_key = self._full_key(key)
        started = time.perf_counter()
        try:
            props = self._client.get_blob_client(full_key).get_blob_properties()
        except ResourceNotFoundError as e:
            raise FileNotFoundError(f"Blob key not found: {full_key}") from e
        finally:
            charge_blob_meta(started)
        return RangeReadStat(size=int(props.size), version=str(props.etag))

    def read_range(self, key: str, offset: int, length: int, version: str) -> bytes:
        """One ranged GET of ``[offset, offset + length)``, conditional on the ETag ``version``.

        Satisfies ``RangeReadBackend``. A rewritten blob fails the ``If-Match`` precondition
        (HTTP 412) and raises ``RangeReadVersionChangedError``; nothing is retried.
        """
        from azure.core import MatchConditions
        from azure.core.exceptions import ResourceModifiedError, ResourceNotFoundError

        full_key = self._full_key(key)
        started = time.perf_counter()
        fetched = 0
        try:
            data = self._client.download_blob(
                full_key,
                offset=offset,
                length=length,
                etag=version,
                match_condition=MatchConditions.IfNotModified,
            ).readall()
            fetched = len(data)
            return data
        except ResourceNotFoundError as e:
            raise FileNotFoundError(f"Blob key not found: {full_key}") from e
        except ResourceModifiedError as e:
            raise RangeReadVersionChangedError(
                f"Blob {full_key} changed since version {version!r} was pinned"
            ) from e
        finally:
            charge_blob_read(fetched, started)

    def write_bytes(self, key: str, data: bytes) -> None:
        full_key = self._full_key(key)
        self._client.upload_blob(name=full_key, data=data, overwrite=True)

    def exists(self, key: str) -> bool:
        full_key = self._full_key(key)
        started = time.perf_counter()
        try:
            return bool(self._client.get_blob_client(full_key).exists())
        finally:
            charge_blob_meta(started)

    def list_keys(self, prefix: str) -> List[str]:
        return list(self.list_entries(prefix))

    def list_entries(self, prefix: str) -> dict[str, float]:
        """Listing plus each blob's ``last_modified``, satisfying ``ListEntriesBackend``."""
        full_prefix = self._full_key(prefix)
        keys: dict[str, float] = {}
        started = time.perf_counter()
        try:
            for raw_key, modified in self._listed(full_prefix).items():
                keys[raw_key.removeprefix(self._prefix)] = modified
        finally:
            charge_blob_meta(started)
        return keys

    def _listed(self, full_prefix: str) -> dict[str, float]:
        if self._list_client is not None:
            container_url = f"{self._account_url}/{self._container}"
            return list_blob_entries(self._list_client, container_url, full_prefix)
        return {
            blob.name: blob.last_modified.timestamp()
            for blob in self._client.list_blobs(name_starts_with=full_prefix)
        }

    def delete(self, key: str) -> None:
        from azure.core.exceptions import ResourceNotFoundError

        full_key = self._full_key(key)
        try:
            self._client.delete_blob(full_key)
        except ResourceNotFoundError:
            pass

    def last_modified(self, key: str) -> datetime:
        """The blob's ``last_modified`` property, as tz-aware UTC."""
        from azure.core.exceptions import ResourceNotFoundError

        full_key = self._full_key(key)
        started = time.perf_counter()
        try:
            props = self._client.get_blob_client(full_key).get_blob_properties()
        except ResourceNotFoundError as e:
            raise FileNotFoundError(f"Blob key not found: {full_key}") from e
        finally:
            charge_blob_meta(started)
        modified: datetime = props.last_modified
        return modified.astimezone(timezone.utc)

    def cas_writer(self) -> ConditionalWriteBackend:
        return self

    def range_reader(self) -> RangeReadBackend:
        return self

    def last_modified_reader(self) -> LastModifiedBackend:
        return self

    def read_bytes_with_version(self, key: str) -> Tuple[bytes, str]:
        """Read bytes plus the blob's ETag as the version token."""
        from azure.core.exceptions import ResourceNotFoundError

        full_key = self._full_key(key)
        started = time.perf_counter()
        fetched = 0
        try:
            data, etag = self._download_whole(full_key)
            fetched = len(data)
        except ResourceNotFoundError as e:
            raise FileNotFoundError(f"Blob key not found: {full_key}") from e
        finally:
            charge_blob_read(fetched, started)
        return data, str(etag)

    def write_bytes_if_match(self, key: str, data: bytes, expected_version: str) -> str:
        """Write iff the blob's current ETag still equals ``expected_version``."""
        from azure.core import MatchConditions
        from azure.core.exceptions import ResourceExistsError, ResourceModifiedError

        full_key = self._full_key(key)
        if expected_version == ABSENT_VERSION:
            match_kwargs: dict[str, Any] = {"match_condition": MatchConditions.IfMissing}
        else:
            match_kwargs = {
                "match_condition": MatchConditions.IfNotModified,
                "etag": expected_version,
            }
        blob = self._client.get_blob_client(full_key)
        try:
            if len(data) <= BLOB_SINGLE_PUT_MAX_BYTES:
                # BlobClient.upload_blob returns the upload-properties dict (with
                # ``etag``); ContainerClient.upload_blob returns a BlobClient, so
                # the etag is only readable by writing through the blob client.
                result = blob.upload_blob(data, overwrite=True, **match_kwargs)
            else:
                result = self._commit_staged_blocks(blob, full_key, data, match_kwargs)
        except (ResourceExistsError, ResourceModifiedError) as e:
            raise StorageWriteConflictError(
                f"Blob conditional write conflict on {full_key}: expected version "
                f"{expected_version!r} no longer current"
            ) from e
        return str(result["etag"])

    @staticmethod
    def _commit_staged_blocks(
        blob: BlobClient, full_key: str, data: bytes, match_kwargs: dict[str, Any]
    ) -> dict[str, Any]:
        """Upload ``data`` as unconditional Put Blocks plus one conditional Put Block List.

        Version CAS stays atomic: staging touches only uncommitted blocks, so the
        condition rides on the single commit. The SDK's chunked ``upload_blob``
        cannot be used for this blob: it generates its own block ids, and Azure
        rejects them (InvalidBlobOrBlock) when the blob already holds blocks of
        another id length, so the ids here copy the length of the existing ones and carry a
        per-attempt random token (concurrent writers never share an uncommitted id).
        The SDK base64-encodes ids itself and ``get_block_list`` decodes them once, so the
        ids here are raw text and the lengths read back are the lengths written.
        A lost race raises at the commit; staged blocks never become visible and
        Azure discards them after a week.
        """
        from azure.core.exceptions import ResourceNotFoundError
        from azure.storage.blob import BlobBlock

        try:
            existing = blob.get_block_list("all")
        except ResourceNotFoundError:
            existing = ([], [])
        id_lengths = {len(block.id) for blocks in existing for block in blocks}
        if len(id_lengths) > 1:
            raise ValueError(f"{full_key} holds block ids of mixed lengths {sorted(id_lengths)}")
        id_length = id_lengths.pop() if id_lengths else BLOB_BLOCK_ID_DIGITS
        if id_length < BLOB_BLOCK_ID_MIN_LENGTH:
            raise ValueError(
                f"{full_key} holds block ids of length {id_length}, too short to extend"
            )
        # One random token per attempt: two writers staging into the same blob never share an
        # id, so one writer's commit can never publish the other's uncommitted bytes.
        token = uuid.uuid4().hex[:BLOB_BLOCK_ID_TOKEN_LENGTH]
        digits = id_length - BLOB_BLOCK_ID_TOKEN_LENGTH
        block_ids = [
            f"{token}{index:0{digits}d}"
            for index in range(-(-len(data) // BLOB_STAGED_BLOCK_BYTES))
        ]
        for index, block_id in enumerate(block_ids):
            start = index * BLOB_STAGED_BLOCK_BYTES
            blob.stage_block(block_id, data[start : start + BLOB_STAGED_BLOCK_BYTES])
        logger.info(
            "blob_conditional_write_staged", extra={"key": full_key, "blocks": len(block_ids)}
        )
        return blob.commit_block_list([BlobBlock(block_id=b) for b in block_ids], **match_kwargs)
