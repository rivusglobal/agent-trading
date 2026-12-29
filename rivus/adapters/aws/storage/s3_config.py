"""Shared botocore ``Config`` for the cached S3 client of ``get_storage_backend()``.

Every S3 client built for that shared backend must use :func:`s3_client_config`, so pool
sizing lives in one place. Other ``boto3.client("s3", ...)`` calls for unrelated buckets are
not covered; extend to them only if they share pool pressure with that client.

botocore's default ``max_pool_connections`` is 10 and several thread-pool fan-outs share the
one client. The fan-outs are enumerated, with the sizing arithmetic, in
``tests/architecture/s3_fanout_allowlist.txt`` (enforced by
``tests/architecture/test_s3_fanout_registry.py``); every new pool must update it. The size
covers the worst case of 67 concurrent claimants with about 1.2x headroom. It is a pool-slot
number only: it does not license raising any fan-out's worker count, each bounded by
whatever binds it first (for shard readers, worker memory: ``workers x peak shard bytes``,
see ``rivus/core/contracts/rivus_constant.py``). The ML-preflight fan-out is sized against
the cold-index worst case, not the warm-cache average.
"""

from __future__ import annotations

from botocore.config import Config

S3_MAX_POOL_CONNECTIONS = 80


def s3_client_config() -> Config:
    """Return the shared botocore ``Config`` for production S3 clients.

    A fresh ``Config`` is returned per call because botocore mutates a
    client's config in place during client construction; sharing one
    instance across clients would leak that state.
    """
    return Config(max_pool_connections=S3_MAX_POOL_CONNECTIONS)
