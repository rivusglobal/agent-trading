"""Operator-driven S3 transfer of the ``<field_name>/<instrument>.parquet`` field tree.

Vendor credentials live only on operator machines while cloud eval reads the same
layout from the shared ``/data``; this is the sanctioned way to move it. An empty
transfer raises :class:`EmptyFieldTransferError`.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

from rivus.core.market_data.fields.constant import FIELDS_DIRNAME, RIVUS_DATABASE_DIRNAME
from rivus.core.market_data.fields.ingestion.constant import (
    FIELD_PUBLIC_NAMES_BY_STORAGE,
    XBRL_NEW_SERIES_SUFFIX,
)
from rivus.core.market_data.paths import get_rivus_database_dir

if TYPE_CHECKING:
    from botocore.client import BaseClient

logger = logging.getLogger(__name__)

_PARQUET_SUFFIX = ".parquet"


class EmptyFieldTransferError(RuntimeError):
    """An upload/download would move zero parquet files (wrong path, bucket or prefix)."""


def default_fields_root() -> Path:
    """Return the standard field-parquet root.

    Must match FieldStore's default root construction.
    """
    return get_rivus_database_dir() / RIVUS_DATABASE_DIRNAME / FIELDS_DIRNAME


def build_s3_client(*, region: str | None = None) -> BaseClient:
    """Build a boto3 S3 client using the standard AWS credential chain."""
    import boto3

    return boto3.client("s3", region_name=region)


def upload_fields_to_s3(
    *, fields_root: Path, bucket: str, prefix: str, s3_client: BaseClient
) -> int:
    """Upload every ``<field>/<instrument>.parquet`` under ``fields_root`` to S3."""
    parquet_files = sorted(
        path
        for path in fields_root.glob(f"*/*{_PARQUET_SUFFIX}")
        if (
            not path.parent.name.endswith(XBRL_NEW_SERIES_SUFFIX)
            or path.parent.name in FIELD_PUBLIC_NAMES_BY_STORAGE
        )
    )
    if not parquet_files:
        raise EmptyFieldTransferError(
            f"No parquet files found under {fields_root} — nothing to upload. "
            "Check --fields-root points at a populated field tree."
        )

    stripped_prefix = prefix.rstrip("/")
    for path in parquet_files:
        relative = path.relative_to(fields_root)
        key = f"{stripped_prefix}/{relative.as_posix()}"
        s3_client.put_object(Bucket=bucket, Key=key, Body=path.read_bytes())

    logger.info(
        "field_s3_upload_complete",
        extra={
            "bucket": bucket,
            "prefix": stripped_prefix,
            "count": len(parquet_files),
            "source": str(fields_root),
        },
    )
    return len(parquet_files)


def download_fields_from_s3(
    *, fields_root: Path, bucket: str, prefix: str, s3_client: BaseClient
) -> int:
    """Download every ``*.parquet`` key under ``prefix`` into ``fields_root``."""
    stripped_prefix = prefix.rstrip("/")
    list_prefix = f"{stripped_prefix}/"

    keys: list[str] = []
    paginator = s3_client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=list_prefix):
        # "Contents" is absent (not an empty list) on a page with zero matches.
        if "Contents" not in page:
            continue
        for obj in page["Contents"]:
            key = obj["Key"]
            if key.endswith(_PARQUET_SUFFIX):
                keys.append(key)

    if not keys:
        raise EmptyFieldTransferError(
            f"No parquet keys found under s3://{bucket}/{list_prefix} — nothing to "
            "download. Check --bucket/--prefix point at a populated upload."
        )

    resolved_root = fields_root.resolve()
    for key in keys:
        relative = key[len(list_prefix) :]
        # S3 prefix matching is a literal string comparison, so a crafted key
        # like "<prefix>/../../etc/x.parquet" passes the listing filter but must
        # never become a filesystem write outside the fields root.
        target = (fields_root / relative).resolve()
        if not target.is_relative_to(resolved_root):
            raise ValueError(
                f"S3 key {key!r} resolves outside the fields root {fields_root} — "
                "refusing to write."
            )
        target.parent.mkdir(parents=True, exist_ok=True)
        body = s3_client.get_object(Bucket=bucket, Key=key)["Body"].read()
        target.write_bytes(body)

    logger.info(
        "field_s3_download_complete",
        extra={
            "bucket": bucket,
            "prefix": list_prefix,
            "count": len(keys),
            "destination": str(fields_root),
        },
    )
    return len(keys)
