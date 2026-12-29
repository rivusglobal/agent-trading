"""Azure Blob storage I/O failures a durable-store read can raise.

Its own module so that ``trading_engine`` never imports both clouds' SDKs.
"""

from __future__ import annotations

from azure.core.exceptions import AzureError

# ``AzureError``: ``HttpResponseError``, ``ServiceRequestError``, ``ServiceResponseError``.
AZURE_STORAGE_READ_ERRORS: tuple[type[BaseException], ...] = (AzureError,)
