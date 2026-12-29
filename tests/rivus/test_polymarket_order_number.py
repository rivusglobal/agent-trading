"""The number of a Polymarket order is known before the post: it is the hash the wallet signed."""

from __future__ import annotations

import pytest
from eth_account import Account

from rivus.adapters.polymarket.trading import signing
from rivus.adapters.polymarket.trading.client import PolymarketClobClient
from rivus.core.trading.brokers.types import FunderSignatureType

_TOKEN = "123456789"
_V2_TOKEN = str(int("01" + "ab" * 18 + "0" * 16 + "0000000001", 16))
_KEY = "0x" + "1" * 64


@pytest.mark.parametrize("token_id", [_TOKEN, _V2_TOKEN], ids=["ctf", "v2"])
@pytest.mark.parametrize("neg_risk", [False, True])
def test_the_order_number_is_the_hash_that_was_signed(token_id: str, neg_risk: bool) -> None:
    signer = signing.signer_of(_KEY)
    wallet = signer.address
    client = PolymarketClobClient(
        host="https://clob.invalid",
        key=_KEY,
        signature_type=FunderSignatureType.PROXY,
        funder=wallet,
    )
    client.seed_market(token_id, tick_size="0.01", neg_risk=neg_risk)
    signed = signing.sign_limit_order(
        signer,
        wallet,
        FunderSignatureType.PROXY,
        signing.OrderTerms(
            token_id=token_id,
            price=0.40,
            size=10.0,
            side="BUY",
            tick_size="0.01",
            neg_risk=neg_risk,
        ),
    )

    number = client.order_number(signed)

    assert Account._recover_hash(number, signature=signed.signature) == wallet
