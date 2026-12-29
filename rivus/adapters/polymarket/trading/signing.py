"""CLOB order and request signing, by Polymarket's unified SDK (``polymarket-client``).

Only its pure functions are used (no SDK client, no SDK network call): every request leaves on
rivus's own bounded, fenced, proxied lanes. They are SDK internals, so the pin is exact and
``tests/adapters/polymarket/test_polymarket_signing.py`` fixes the bytes they produce.

A token id in the Protocol V2 position namespace is signed for the V2 exchange with domain
version 3; every other token for the CTF exchanges with domain version 2.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from decimal import Decimal
from types import MappingProxyType
from typing import Final, Literal

from eth_account import Account
from eth_account.messages import _hash_eip191_message, encode_typed_data
from eth_account.signers.local import LocalAccount
from polymarket._internal.actions.orders.context import (
    resolve_order_exchange_address,
    resolve_rounding_config,
)
from polymarket._internal.actions.orders.limit import _compute_limit_order_amounts
from polymarket._internal.actions.orders.orders import create_signed_order, create_unsigned_order
from polymarket._internal.actions.orders.post import build_post_order_request
from polymarket._internal.actions.orders.typed_data import (
    build_order_signature,
    build_order_typed_data,
)
from polymarket._internal.actions.orders.types import OrderDraft, UnsignedOrder
from polymarket._internal.environment import PRODUCTION_CONFIG
from polymarket._internal.hmac import build_hmac_signature
from polymarket._internal.l1_auth import sign_api_key_auth
from polymarket._internal.protocol import is_v2_position_id
from polymarket._internal.wallet import WalletType
from polymarket.errors import SigningError
from polymarket.models.clob import ApiKeyCreds
from polymarket.models.clob.orders import SignedOrder
from polymarket.models.types import TokenId
from polymarket.types import EvmAddress, HexString

from rivus.core.trading.brokers.types import FunderSignatureType

OrderSideText = Literal["BUY", "SELL"]

_WALLET_TYPES: Final = MappingProxyType[FunderSignatureType, WalletType](
    {
        FunderSignatureType.PROXY: "POLY_PROXY",
        FunderSignatureType.SAFE: "GNOSIS_SAFE",
        FunderSignatureType.DEPOSIT_WALLET: "DEPOSIT_WALLET",
    }
)


@dataclass(frozen=True)
class OrderTerms:
    """One GTC limit order as it will be signed."""

    token_id: str
    price: float
    size: float
    side: OrderSideText
    tick_size: str
    neg_risk: bool


def signer_of(private_key: str) -> LocalAccount:
    """The wallet's signing account; ``ValueError`` when the key is not one."""
    return Account.from_key(private_key)


def api_creds(key: str, secret: str, passphrase: str) -> ApiKeyCreds:
    return ApiKeyCreds.model_validate({"apiKey": key, "secret": secret, "passphrase": passphrase})


def order_side(side: str) -> OrderSideText:
    """``side`` as the venue spells it; ``ValueError`` for anything else."""
    if side == "BUY":
        return "BUY"
    if side == "SELL":
        return "SELL"
    raise ValueError(f"unknown order side: {side!r}")


def l1_headers(signer: LocalAccount) -> dict[str, str]:
    """Wallet-signed headers, for creating or deriving API credentials."""
    signed = sign_api_key_auth(
        signer,
        chain_id=PRODUCTION_CONFIG.chain_id,
        timestamp=int(time.time()),
    )
    return {
        "POLY_ADDRESS": signed.address,
        "POLY_SIGNATURE": signed.signature,
        "POLY_TIMESTAMP": str(signed.timestamp),
        "POLY_NONCE": str(signed.nonce),
    }


def l2_headers(
    signer: LocalAccount,
    creds: ApiKeyCreds,
    method: str,
    path: str,
    body: str | None = None,
) -> dict[str, str]:
    """API-credential headers. ``body`` must be the exact string that is sent."""
    # The SDK pads a truncated secret and signs with it; refuse it before anything is sent.
    if len(creds.secret) % 4:
        raise SigningError("the API secret is not padded base64")
    sent_at = int(time.time())
    return {
        "POLY_ADDRESS": signer.address,
        "POLY_SIGNATURE": build_hmac_signature(
            secret=creds.secret, timestamp=sent_at, method=method, path=path, body=body
        ),
        "POLY_TIMESTAMP": str(sent_at),
        "POLY_API_KEY": creds.key,
        "POLY_PASSPHRASE": creds.passphrase,
    }


def sign_limit_order(
    signer: LocalAccount,
    funder: str,
    signature_type: FunderSignatureType,
    terms: OrderTerms,
) -> SignedOrder:
    """Sign one GTC limit order. Nothing is sent.

    The price is rounded to the tick's decimals and must lie in ``[tick, 1 - tick]``; the size
    is floored to the venue's two decimals. ``ValueError`` when the price is out of range."""
    tick = Decimal(terms.tick_size)
    rounding = resolve_rounding_config(tick)
    if not float(tick) <= terms.price <= 1 - float(tick):
        raise ValueError(f"invalid price ({terms.price}) for tick size {terms.tick_size}")
    scale = 10**rounding.price
    offered, requested = _compute_limit_order_amounts(
        price=Decimal(str(round(terms.price * scale) / scale)),
        size=Decimal(str(terms.size)),
        side=terms.side,
        tick_size=tick,
    )
    token_id = TokenId(terms.token_id)
    wallet = EvmAddress(funder)
    draft = OrderDraft(
        chain_id=PRODUCTION_CONFIG.chain_id,
        exchange_address=resolve_order_exchange_address(
            PRODUCTION_CONFIG, asset_id=token_id, neg_risk=terms.neg_risk
        ),
        expiration=0,
        funder_address=wallet,
        offered_amount=offered,
        order_type="GTC",
        side=terms.side,
        signer=EvmAddress(signer.address),
        requested_amount=requested,
        asset_id=token_id,
    )
    unsigned = create_unsigned_order(
        draft, wallet=wallet, wallet_type=_WALLET_TYPES[signature_type]
    )
    signed = signer.sign_typed_data(full_message=build_order_typed_data(unsigned))
    return create_signed_order(
        unsigned, build_order_signature(unsigned, HexString(f"0x{signed.signature.hex()}"))
    )


def order_number(order: SignedOrder, *, neg_risk: bool) -> str:
    """The number the CLOB gives this order: the EIP-712 hash of the order without its
    signature, over the exchange contract it was signed for."""
    token_id = TokenId(order.token_id)
    unsigned = UnsignedOrder(
        builder=order.builder,
        chain_id=PRODUCTION_CONFIG.chain_id,
        exchange_address=resolve_order_exchange_address(
            PRODUCTION_CONFIG, asset_id=token_id, neg_risk=neg_risk
        ),
        expiration=order.expiration,
        maker=order.maker,
        maker_amount=order.maker_amount,
        metadata=order.metadata,
        order_type=order.order_type,
        salt=order.salt,
        side=order.side,
        signature_type=order.signature_type,
        signer=order.signer,
        taker_amount=order.taker_amount,
        timestamp=order.timestamp,
        token_id=token_id,
        protocol_version="3" if is_v2_position_id(token_id) else "2",
    )
    message = encode_typed_data(full_message=build_order_typed_data(unsigned))
    return f"0x{_hash_eip191_message(message).hex()}"


def order_request_body(order: SignedOrder, owner_api_key: str) -> dict[str, object]:
    """The ``POST /order`` JSON for a signed order."""
    _, body = build_post_order_request(order, owner_api_key=owner_api_key)
    return body
