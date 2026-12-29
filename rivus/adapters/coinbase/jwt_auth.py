"""Signing with a Coinbase key: one ES256 JWT per request.

docs.cdp.coinbase.com, "Coinbase App API Key Authentication": a key is a name
(``organizations/<id>/apiKeys/<id>``) and an EC private key, ES256 is the only algorithm the
Advanced Trade calls take (Ed25519 is not supported), and a JWT lives two minutes.
"""

from __future__ import annotations

import re
import textwrap
from typing import Final

from coinbase import jwt_generator
from cryptography.exceptions import UnsupportedAlgorithm
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec

_NOT_A_KEY: Final = (
    "This is not a Coinbase private key. Copy the whole key, from BEGIN to END. "
    "When you create the key, choose ECDSA as the signature algorithm."
)
_FRAMED: Final = re.compile(
    r"-----BEGIN ((?:EC )?PRIVATE KEY)-----(.*?)-----END \1-----", re.DOTALL
)


class CoinbaseKeyError(ValueError):
    """The secret cannot sign. The message never holds any of it."""


def coinbase_private_key_pem(secret: str) -> str:
    """A pasted key as a PEM: with its line breaks, with ``\\n`` written out, or with none."""
    text = secret.replace("\\r", "").replace("\\n", "\n").strip()
    framed = _FRAMED.search(text)
    # A bare body (an environment variable without the frame lines) is read as an EC key.
    label, body = framed.groups() if framed else ("EC PRIVATE KEY", text)
    lines = "\n".join(textwrap.wrap("".join(body.split()), 64))
    pem = f"-----BEGIN {label}-----\n{lines}\n-----END {label}-----\n"
    try:
        key = serialization.load_pem_private_key(pem.encode("utf-8"), password=None)
    except (ValueError, TypeError, UnsupportedAlgorithm):
        # No cause attached: nothing of the key may reach a traceback.
        raise CoinbaseKeyError(_NOT_A_KEY) from None
    if isinstance(key, ec.EllipticCurvePrivateKey) and isinstance(key.curve, ec.SECP256R1):
        return pem
    raise CoinbaseKeyError(_NOT_A_KEY)


def coinbase_rest_jwt(method: str, path: str, api_key: str, api_secret: str) -> str:
    """The bearer token for one call; ``path`` carries no query string."""
    return jwt_generator.build_rest_jwt(
        jwt_generator.format_jwt_uri(method.upper(), path),
        api_key,
        coinbase_private_key_pem(api_secret),
    )
