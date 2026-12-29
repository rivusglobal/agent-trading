"""Order and auth signing against what the replaced CLOB SDK (1.0.1) produced for the same inputs.

The fixture holds that client's output for a throwaway, never-funded key, with salt and clock
fixed. A venue accepts an order only if these bytes are right, so they are pinned exactly.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from eth_account import Account
from eth_account.messages import encode_typed_data
from polymarket._internal.actions.orders import orders as sdk_orders
from polymarket._internal.actions.orders.typed_data import build_order_typed_data
from polymarket.models.clob.orders import SignedOrder
from polymarket.types import EvmAddress

from rivus.adapters.polymarket.trading import signing
from rivus.core.trading.brokers.types import FunderSignatureType

GOLDEN = json.loads(
    (Path(__file__).parent / "fixtures/order_signing/replaced_sdk_1_0_1.json").read_text()
)
SIGNER = signing.signer_of("0x" + "11" * 32)
CREDS = signing.api_creds("k", "c2VjcmV0c2VjcmV0c2VjcmV0c2VjcmV0", "p")


def _sign(case: dict[str, Any], token_id: str) -> SignedOrder:
    terms = signing.OrderTerms(
        token_id=token_id,
        price=case["price"],
        size=case["size"],
        side=case["side"],
        tick_size=case["tick_size"],
        neg_risk=case["neg_risk"],
    )
    wallet_type = FunderSignatureType(case["signature_type"])
    return signing.sign_limit_order(SIGNER, GOLDEN["funder"], wallet_type, terms)


@pytest.mark.parametrize("case", GOLDEN["orders"])
def test_the_signed_order_body_is_what_the_replaced_client_sent(
    case: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    expected = dict(case["body"])
    # The unified SDK omits ``postOnly`` when false; the venue's default is false.
    assert expected.pop("postOnly") is False
    monkeypatch.setattr(sdk_orders, "_generate_salt", lambda: expected["order"]["salt"])
    monkeypatch.setattr(sdk_orders, "_current_timestamp_ms", lambda: GOLDEN["timestamp_ms"])

    body = signing.order_request_body(_sign(case, GOLDEN["token_id"]), "k")

    assert body == expected


def test_auth_headers_are_what_the_replaced_client_sent(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(signing.time, "time", lambda: 1_798_000_000.0)

    assert signing.l1_headers(SIGNER) == GOLDEN["l1_headers"]
    delete = signing.l2_headers(SIGNER, CREDS, "DELETE", "/order", '{"orderID":"0xab"}')
    assert delete == GOLDEN["l2_delete_order_headers"]


def test_a_protocol_v2_asset_is_signed_for_exchange_v3() -> None:
    position_id = str(int("01" + "ab" * 18 + "0" * 16 + "0000000001", 16))
    case = GOLDEN["orders"][0]

    order = _sign(case, position_id)

    unsigned = sdk_orders.UnsignedOrder(
        **{
            name: getattr(order, name)
            for name in (
                "builder expiration maker maker_amount metadata order_type salt side "
                "signature_type signer taker_amount timestamp token_id"
            ).split()
        },
        chain_id=137,
        exchange_address=EvmAddress("0xe3333700cA9d93003F00f0F71f8515005F6c00Aa"),
        protocol_version="3",
    )
    message = encode_typed_data(full_message=build_order_typed_data(unsigned))
    assert Account.recover_message(message, signature=order.signature) == SIGNER.address


@pytest.mark.parametrize("price", [0.001, 0.999])
def test_a_price_off_the_tick_range_is_refused(price: float) -> None:
    with pytest.raises(ValueError, match="invalid price"):
        _sign({**GOLDEN["orders"][0], "price": price}, GOLDEN["token_id"])
