"""Polymarket US request signing.

``X-PM-Signature`` = base64(Ed25519(secret[:32]).sign(f"{ts}{METHOD}{path}")), ``path`` including
the ``/v1`` prefix; the caller owns the clock (timestamp is an input).
"""

from __future__ import annotations

import base64

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

ACCESS_KEY_HEADER = "X-PM-Access-Key"
TIMESTAMP_HEADER = "X-PM-Timestamp"
SIGNATURE_HEADER = "X-PM-Signature"
_SEED_BYTES = 32
_SECRET_BYTES = (32, 64)


def sign_request(
    key_id: str, secret_b64: str, timestamp_ms: int, method: str, path: str
) -> dict[str, str]:
    """Return the three auth headers for one request.

    OPEN QUESTION (execution phase): the docs do not say whether the query string is part of
    the signed path; ``path`` is signed exactly as given, so callers pass it without a query.
    """
    if isinstance(timestamp_ms, bool) or not isinstance(timestamp_ms, int):
        raise TypeError(f"timestamp_ms must be an int, got {type(timestamp_ms).__name__}")
    secret = base64.b64decode(secret_b64, validate=True)
    if len(secret) not in _SECRET_BYTES:
        raise ValueError(f"Polymarket US secret must decode to 32 or 64 bytes, got {len(secret)}")
    if not path.startswith("/v1/"):
        raise ValueError(f"Polymarket US path must start with /v1/, got {path!r}")
    timestamp = str(timestamp_ms)
    message = f"{timestamp}{method.upper()}{path}".encode()
    signature = Ed25519PrivateKey.from_private_bytes(secret[:_SEED_BYTES]).sign(message)
    return {
        ACCESS_KEY_HEADER: key_id,
        TIMESTAMP_HEADER: timestamp,
        SIGNATURE_HEADER: base64.b64encode(signature).decode("ascii"),
    }
