"""One Azure ``BlobServiceClient`` per storage account per process."""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING

from rivus.adapters.azure.storage.credential import get_azure_credential
from rivus.core.contracts.rivus_constant import BLOB_HTTP_POOL_MAXSIZE
from rivus.core.infra.process.state import register_process_cache

if TYPE_CHECKING:
    from azure.core import PipelineClient
    from azure.core.pipeline.transport import RequestsTransport
    from azure.core.rest import HttpRequest, HttpResponse
    from azure.storage.blob import BlobServiceClient

_LIST_RETRY_INITIAL_BACKOFF_SECONDS = 1
_LIST_RETRY_INCREMENT_BASE = 2
_LIST_RETRY_TOTAL = 2
_LIST_RETRY_JITTER_RANGE = 1

_BLOB_SERVICE_CLIENT_CACHE: dict[str, BlobServiceClient] = {}
_BLOB_LIST_CLIENT_CACHE: dict[str, PipelineClient[HttpRequest, HttpResponse]] = {}
_BLOB_SERVICE_CLIENT_LOCK = threading.Lock()


def _blob_transport() -> RequestsTransport:
    """azure-core's own transport (its adapter, block size and no-retry policy kept) with the
    connection pool resized to :data:`BLOB_HTTP_POOL_MAXSIZE`."""
    from azure.core.pipeline.transport import RequestsTransport

    transport = RequestsTransport()
    transport.open()
    for scheme in ("https://", "http://"):
        transport.session.get_adapter(scheme).init_poolmanager(
            BLOB_HTTP_POOL_MAXSIZE, BLOB_HTTP_POOL_MAXSIZE
        )
    return transport


def get_blob_service_client(account_url: str) -> BlobServiceClient:
    """Return the process's ``BlobServiceClient`` for ``account_url``."""
    if not account_url:
        raise ValueError("get_blob_service_client requires a non-empty account_url")
    with _BLOB_SERVICE_CLIENT_LOCK:
        if account_url not in _BLOB_SERVICE_CLIENT_CACHE:
            # Lazy: azure-storage-blob is an optional dependency, absent off Azure.
            from azure.storage.blob import BlobServiceClient

            _BLOB_SERVICE_CLIENT_CACHE[account_url] = BlobServiceClient(
                account_url, credential=get_azure_credential(), transport=_blob_transport()
            )
        return _BLOB_SERVICE_CLIENT_CACHE[account_url]


def get_blob_list_client(account_url: str) -> PipelineClient[HttpRequest, HttpResponse]:
    """The process's raw pipeline for List Blobs (:mod:`rivus.adapters.azure.storage.listing`):
    same credential, transport pool size and storage retry policy as the service client."""
    with _BLOB_SERVICE_CLIENT_LOCK:
        if account_url not in _BLOB_LIST_CLIENT_CACHE:
            from azure.core import PipelineClient
            from azure.core.pipeline.policies import (
                BearerTokenCredentialPolicy,
                HeadersPolicy,
            )
            from azure.storage.blob import ExponentialRetry

            _BLOB_LIST_CLIENT_CACHE[account_url] = PipelineClient(
                account_url,
                policies=[
                    HeadersPolicy(),
                    ExponentialRetry(
                        initial_backoff=_LIST_RETRY_INITIAL_BACKOFF_SECONDS,
                        increment_base=_LIST_RETRY_INCREMENT_BASE,
                        retry_total=_LIST_RETRY_TOTAL,
                        random_jitter_range=_LIST_RETRY_JITTER_RANGE,
                    ),
                    BearerTokenCredentialPolicy(
                        get_azure_credential(), "https://storage.azure.com/.default"
                    ),
                ],
                transport=_blob_transport(),
            )
        return _BLOB_LIST_CLIENT_CACHE[account_url]


register_process_cache(
    "rivus.adapters.azure.storage.service_client._BLOB_LIST_CLIENT_CACHE",
    _BLOB_LIST_CLIENT_CACHE.clear,
)
register_process_cache(
    "rivus.adapters.azure.storage.service_client._BLOB_SERVICE_CLIENT_CACHE",
    _BLOB_SERVICE_CLIENT_CACHE.clear,
)
