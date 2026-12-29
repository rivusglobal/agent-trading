"""One boto3 S3 client per region per process (thread-safe, so its pool stays warm)."""

from __future__ import annotations

import threading

from botocore.client import BaseClient

from rivus.adapters.aws.storage.s3_config import s3_client_config
from rivus.core.infra.process.state import register_process_cache

_S3_CLIENT_CACHE: dict[str | None, BaseClient] = {}
_S3_CLIENT_LOCK = threading.Lock()


def get_s3_client(region: str | None) -> BaseClient:
    """Return the process's boto3 S3 client for ``region``.

    ``region`` is passed to boto3 verbatim; ``None`` defers to boto3's own
    region chain, exactly as a direct ``boto3.client("s3")`` call would.
    """
    with _S3_CLIENT_LOCK:
        if region not in _S3_CLIENT_CACHE:
            import boto3

            _S3_CLIENT_CACHE[region] = boto3.client(
                "s3", region_name=region, config=s3_client_config()
            )
        return _S3_CLIENT_CACHE[region]


register_process_cache("rivus.adapters.aws.storage.client._S3_CLIENT_CACHE", _S3_CLIENT_CACHE.clear)
