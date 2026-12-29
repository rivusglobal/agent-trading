"""S3StorageBackend — S3-backed StorageBackend using boto3."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import TYPE_CHECKING, List, Tuple

from rivus.adapters.aws.storage.s3_config import s3_client_config
from rivus.core.infra.instrumentation.request_timing import charge_blob_meta, charge_blob_read
from rivus.core.infra.storage.base import (
    ABSENT_VERSION,
    ConditionalWriteBackend,
    LastModifiedBackend,
    StorageBackend,
    StorageWriteConflictError,
)

if TYPE_CHECKING:
    from botocore.client import BaseClient


class S3StorageBackend(StorageBackend):
    """S3 storage backend using boto3."""

    def __init__(
        self,
        bucket: str,
        region: str = "us-east-1",
        prefix: str = "",
        client: BaseClient | None = None,
    ) -> None:
        import boto3

        self._bucket = bucket
        self._prefix = prefix.rstrip("/") + "/" if prefix else ""
        self._client = (
            client
            if client is not None
            else boto3.client("s3", region_name=region, config=s3_client_config())
        )

    def __repr__(self) -> str:
        return f"S3StorageBackend(bucket={self._bucket}, prefix={self._prefix!r})"

    @property
    def locator(self) -> str:
        return f"s3://{self._bucket}/{self._prefix}"

    def _full_key(self, key: str) -> str:
        return f"{self._prefix}{key}"

    def read_bytes(self, key: str) -> bytes:
        from botocore.exceptions import ClientError

        full_key = self._full_key(key)
        started = time.perf_counter()
        fetched = 0
        try:
            response = self._client.get_object(Bucket=self._bucket, Key=full_key)
            body = response["Body"]
            try:
                data: bytes = body.read()
            finally:
                body.close()
            fetched = len(data)
            return data
        except ClientError as e:
            if e.response["Error"]["Code"] == "NoSuchKey":
                raise FileNotFoundError(f"S3 key not found: {full_key}") from e
            raise
        finally:
            charge_blob_read(fetched, started)

    def write_bytes(self, key: str, data: bytes) -> None:
        full_key = self._full_key(key)
        self._client.put_object(Bucket=self._bucket, Key=full_key, Body=data)

    def exists(self, key: str) -> bool:
        from botocore.exceptions import ClientError

        full_key = self._full_key(key)
        started = time.perf_counter()
        try:
            self._client.head_object(Bucket=self._bucket, Key=full_key)
            return True
        except ClientError as e:
            # HeadObject returns "404" (HTTP status) while GetObject returns "NoSuchKey".
            # This asymmetry is S3-specific — do not "fix" to be consistent with read_bytes.
            if e.response["Error"]["Code"] == "404":
                return False
            raise
        finally:
            charge_blob_meta(started)

    def list_keys(self, prefix: str) -> List[str]:
        return list(self.list_entries(prefix))

    def list_entries(self, prefix: str) -> dict[str, float]:
        """Listing plus each object's ``LastModified``, at no extra request over listing keys."""
        full_prefix = self._full_key(prefix)
        keys: dict[str, float] = {}
        continuation_token = None
        started = time.perf_counter()
        try:
            while True:
                kwargs = {
                    "Bucket": self._bucket,
                    "Prefix": full_prefix,
                }
                if continuation_token:
                    kwargs["ContinuationToken"] = continuation_token

                response = self._client.list_objects_v2(**kwargs)

                for obj in response.get("Contents", []):
                    # Strip our prefix to return keys relative to backend root
                    raw_key = obj["Key"]
                    if self._prefix and raw_key.startswith(self._prefix):
                        relative_key = raw_key[len(self._prefix) :]
                    else:
                        relative_key = raw_key
                    keys[relative_key] = obj["LastModified"].timestamp()

                if response.get("IsTruncated"):
                    continuation_token = response["NextContinuationToken"]
                else:
                    break
        finally:
            charge_blob_meta(started)

        return keys

    def delete(self, key: str) -> None:
        full_key = self._full_key(key)
        self._client.delete_object(Bucket=self._bucket, Key=full_key)

    def last_modified(self, key: str) -> datetime:
        """The object's S3 ``LastModified`` metadata, as tz-aware UTC.

        Satisfies ``LastModifiedBackend``. boto3 already returns a tz-aware
        datetime; it is converted to UTC so callers can compare write times
        across backends without knowing the client's configured timezone.
        """
        from botocore.exceptions import ClientError

        full_key = self._full_key(key)
        started = time.perf_counter()
        try:
            response = self._client.head_object(Bucket=self._bucket, Key=full_key)
        except ClientError as e:
            if e.response["Error"]["Code"] == "404":
                raise FileNotFoundError(f"S3 key not found: {full_key}") from e
            raise
        finally:
            charge_blob_meta(started)
        modified: datetime = response["LastModified"]
        return modified.astimezone(timezone.utc)

    def cas_writer(self) -> ConditionalWriteBackend:
        return self

    def last_modified_reader(self) -> LastModifiedBackend:
        return self

    @property
    def version_token_matches_cas(self) -> bool:
        return True

    def version_token(self, key: str) -> str | None:
        """Exact S3 ETag from ``head_object`` so same-second rewrites never tie."""
        from botocore.exceptions import ClientError

        full_key = self._full_key(key)
        started = time.perf_counter()
        try:
            response = self._client.head_object(Bucket=self._bucket, Key=full_key)
        except ClientError as exc:
            if exc.response["Error"]["Code"] == "404":
                raise FileNotFoundError(f"S3 key not found: {full_key}") from exc
            raise
        finally:
            charge_blob_meta(started)
        return str(response["ETag"])

    def read_bytes_with_version(self, key: str) -> Tuple[bytes, str]:
        """Read bytes plus the object's ETag as the version token."""
        from botocore.exceptions import ClientError

        full_key = self._full_key(key)
        started = time.perf_counter()
        fetched = 0
        try:
            response = self._client.get_object(Bucket=self._bucket, Key=full_key)
            body = response["Body"]
            try:
                data: bytes = body.read()
            finally:
                body.close()
            fetched = len(data)
            return data, response["ETag"]
        except ClientError as e:
            if e.response["Error"]["Code"] == "NoSuchKey":
                raise FileNotFoundError(f"S3 key not found: {full_key}") from e
            raise
        finally:
            charge_blob_read(fetched, started)

    def write_bytes_if_match(self, key: str, data: bytes, expected_version: str) -> str:
        """Write iff the object's current ETag still equals ``expected_version``.

        ``ABSENT_VERSION`` is the cross-backend create-if-absent sentinel; S3
        expresses it as ``If-None-Match: *`` (succeed only when no object
        exists), since ``If-Match`` cannot describe a nonexistent object.
        """
        from botocore.exceptions import ClientError

        full_key = self._full_key(key)
        if expected_version == ABSENT_VERSION:
            conditional_kwargs = {"IfNoneMatch": "*"}
        else:
            conditional_kwargs = {"IfMatch": expected_version}
        try:
            response = self._client.put_object(
                Bucket=self._bucket, Key=full_key, Body=data, **conditional_kwargs
            )
        except ClientError as e:
            code = e.response["Error"]["Code"]
            # 412 PreconditionFailed = version mismatch / object already exists;
            # 409 ConditionalRequestConflict = a concurrent conditional write on
            # the same key is in flight. Both mean "lost the race" to the caller.
            if code in ("PreconditionFailed", "412", "ConditionalRequestConflict", "409"):
                raise StorageWriteConflictError(
                    f"S3 conditional write conflict on {full_key}: expected version "
                    f"{expected_version!r} no longer current"
                ) from e
            raise
        return response["ETag"]
