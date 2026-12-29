"""A paper engine's wallet-positions activation file: A and the wallet's holdings at A.

One small JSON file per (wallet, engine), created once and never rewritten.
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, Mapping

from rivus.core.market_data.errors.code import stored_class_name
from rivus.core.market_data.fields.constant import RIVUS_DATABASE_DIRNAME
from rivus.core.market_data.fields.ingestion.constant import (
    ACTIVATION_SUFFIX,
    FIELD_PRODUCER_WATERMARK_DIRNAME,
)
from rivus.core.market_data.fields.ingestion.error.errors import ActivationInstantUnreadableError
from rivus.core.market_data.fields.ingestion.wallet.flow_identity import is_wallet_address
from rivus.core.market_data.local_file_io import require_local_file_io
from rivus.core.market_data.paths import get_rivus_database_dir

_ENGINE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


def require_engine_id_usable_in_file_name(engine_id: str) -> None:
    """Raise ``TypeError`` for a non-string id and ``ValueError`` for one unusable in a file
    name."""
    if type(engine_id) is not str:
        raise TypeError(f"engine id must be a str, got {type(engine_id).__name__}")
    if not _ENGINE_ID.fullmatch(engine_id):
        raise ValueError(f"engine id {engine_id!r} is not usable in a file name")


def read_activation(path: Path) -> datetime:
    """A, or :class:`ActivationInstantUnreadableError` when missing or not an aware instant."""
    if not path.exists():
        raise ActivationInstantUnreadableError(path, "missing")
    try:
        instant = datetime.fromisoformat(json.loads(_read_bytes(path))["activation"])
    except (ValueError, KeyError, TypeError) as exc:
        raise ActivationInstantUnreadableError(path, f"corrupt ({stored_class_name(exc)})") from exc
    if instant.tzinfo is None:
        raise ActivationInstantUnreadableError(path, "corrupt (no UTC offset)")
    return instant


def wallet_positions_activation_path(wallet: str, engine_id: str) -> Path:
    """One engine's positions activation for ``wallet``: A and the wallet's holdings at A."""
    if not is_wallet_address(wallet):
        raise ValueError(f"wallet {wallet!r} is not a lowercase 0x + 40 hex address")
    require_engine_id_usable_in_file_name(engine_id)
    return (
        get_rivus_database_dir()
        / RIVUS_DATABASE_DIRNAME
        / FIELD_PRODUCER_WATERMARK_DIRNAME
        / f"wallet_positions_{wallet}{ACTIVATION_SUFFIX}.{engine_id}.json"
    )


def claim_wallet_positions_activation(
    path: Path, instant: datetime, baseline: Mapping[str, Decimal]
) -> bool:
    """Record A and the holdings at A once, in one file; ``False`` when one exists."""
    return _create_json_if_absent(
        path,
        {
            "activation": instant.isoformat(),
            "baseline": {instrument: str(shares) for instrument, shares in baseline.items()},
        },
    )


def read_wallet_positions_baseline(path: Path) -> dict[str, Decimal]:
    """The holdings at A recorded with :func:`claim_wallet_positions_activation`; read A itself
    with :func:`read_activation`. Missing or corrupt raises ActivationInstantUnreadableError."""
    if not path.exists():
        raise ActivationInstantUnreadableError(path, "missing")
    try:
        raw = json.loads(_read_bytes(path))["baseline"]
        baseline = {str(k): Decimal(v) for k, v in raw.items()}
    except (ValueError, KeyError, TypeError, AttributeError, ArithmeticError) as exc:
        raise ActivationInstantUnreadableError(path, f"corrupt ({stored_class_name(exc)})") from exc
    if any(not shares.is_finite() for shares in baseline.values()):
        raise ActivationInstantUnreadableError(path, "corrupt (non-finite baseline)")
    return baseline


def _read_bytes(path: Path) -> bytes:
    file_port = require_local_file_io()
    return file_port.read_bytes(path)


def _create_json_if_absent(path: Path, payload: dict[str, Any]) -> bool:
    """Create ``path`` holding ``payload`` whole or not at all; ``False`` when it already exists.

    Durable: the content is fsynced before it is published and the directory after, so a power
    loss never leaves a claim that reads as absent after it was reported made.
    """
    return require_local_file_io().create_bytes_if_absent(path, json.dumps(payload).encode())
