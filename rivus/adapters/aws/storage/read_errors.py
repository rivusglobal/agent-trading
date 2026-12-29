"""AWS storage I/O failures a durable-store read can raise.

Its own module so that ``trading_engine`` never imports both clouds' SDKs.
"""

from __future__ import annotations

from botocore.exceptions import BotoCoreError, ClientError

# ``ClientError``: a non-404 service error (throttling, 5xx). ``BotoCoreError``:
# connection/timeouts.
AWS_STORAGE_READ_ERRORS: tuple[type[BaseException], ...] = (ClientError, BotoCoreError)
