"""OKX place-order outcome, decided by the shared ``settle_place`` on real-shaped v5 answers."""

from __future__ import annotations

import json
import time
from collections.abc import Mapping
from decimal import Decimal
from typing import TypeAlias
from urllib.parse import parse_qsl, urlsplit

import pytest
import requests
from urllib3.exceptions import MaxRetryError, NewConnectionError

from rivus.adapters.local.bounded_caller import BoundedCaller
from rivus.adapters.okx.market_data.exchange import OKX_BASE_URL, OKXExchangeAdapter
from rivus.adapters.okx.types import OkxConnection
from rivus.core.contracts.signal import SignalOrderType
from rivus.core.contracts.types import OrderDeclineReason
from rivus.core.trading.exchange import Order
from rivus.core.trading.live.constant import PLACE_SETTLE_DEADLINE_SECONDS
from rivus.core.trading.live.execution_engine import OrderStateUnknownError, OrderSubmission

ORDER_PATH = "/api/v5/trade/order"
CANCEL_PATH = "/api/v5/trade/cancel-order"
INSTRUMENTS_PATH = "/api/v5/public/instruments"
CONFIG_PATH = "/api/v5/account/config"
PERP = "okx_perp:BTC-USDT-SWAP"
INST_ID = "BTC-USDT-SWAP"
Body: TypeAlias = Mapping[str, object] | str
Reply: TypeAlias = requests.Response | Exception


def _response(body: Body, status: int = 200) -> requests.Response:
    response = requests.Response()
    response.status_code = status
    response._content = (body if isinstance(body, str) else json.dumps(body)).encode()
    return response


def _accepted(ord_id: str) -> dict[str, object]:
    return {
        "code": "0",
        "msg": "",
        "data": [{"clOrdId": "clid1", "ordId": ord_id, "tag": "", "sCode": "0", "sMsg": ""}],
    }


def _per_order(s_code: str, s_msg: str = "Order failed") -> dict[str, object]:
    return {
        "code": "1",
        "msg": "All operations failed",
        "data": [{"clOrdId": "clid1", "ordId": "", "tag": "", "sCode": s_code, "sMsg": s_msg}],
    }


def _top_level(code: str, msg: str = "Endpoint request timeout") -> dict[str, object]:
    return {"code": code, "msg": msg, "data": []}


def _listed(**overrides: str) -> dict[str, object]:
    row = {
        "ordId": "venue-1",
        "clOrdId": "clid1",
        "instId": INST_ID,
        "instType": "SWAP",
        "side": "buy",
        "sz": "5",
        "px": "",
        "state": "live",
        "accFillSz": "0",
        **overrides,
    }
    return {"code": "0", "msg": "", "data": [row]}


NOT_FOUND = {"code": "51603", "msg": "Order does not exist", "data": []}


class FakeOkx(requests.Session):
    """Answers each (method, path) from its queue; instrument and account-config reads are fixed."""

    def __init__(self, place: Reply, lookups: list[Reply] | None = None) -> None:
        super().__init__()
        self.replies: dict[tuple[str, str], list[Reply]] = {
            ("POST", ORDER_PATH): [place],
            ("GET", ORDER_PATH): list(lookups or []),
            ("POST", CANCEL_PATH): [],
        }
        self.sent: list[tuple[str, str, dict[str, str]]] = []
        self.events: list[str] = []

    def get(self, url, **kwargs):
        self.events.append("request")
        parts = urlsplit(url)
        if parts.path == INSTRUMENTS_PATH:
            info = {"instId": INST_ID, "ctType": "linear", "ctVal": "0.01", "ctMult": "1"}
            sizes = {"lotSz": "1", "minSz": "1", "tickSz": "0.1"}
            return _response({"code": "0", "data": [{**info, **sizes}]})
        if parts.path == CONFIG_PATH:
            return _response({"code": "0", "data": [{"posMode": "net_mode"}]})
        return self._next("GET", parts.path, dict(parse_qsl(parts.query)))

    def post(self, url, data=None, json=None, **kwargs):
        self.events.append("request")
        return self._next("POST", urlsplit(url).path, _json_loads(data))

    def _next(self, method: str, path: str, params: dict[str, str]) -> requests.Response:
        self.sent.append((method, path, params))
        reply = self.replies[(method, path)].pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    def lookups(self) -> int:
        return sum(1 for sent in self.sent if sent[:2] == ("GET", ORDER_PATH))


def _json_loads(data: str) -> dict[str, str]:
    return json.loads(data)


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(time, "sleep", lambda _seconds: None)


def _adapter(venue: FakeOkx) -> OKXExchangeAdapter:
    return OKXExchangeAdapter(
        api_key="k",
        api_secret="s",
        passphrase="p",
        connection=OkxConnection(OKX_BASE_URL, 1000),
        http_client=venue,
    )


def _order() -> Order:
    """A 0.05 BTC market buy: 5 contracts of ctVal 0.01."""
    return Order(
        order_id="clid1",
        instrument_id=PERP,
        order_type=SignalOrderType.MARKET,
        side="buy",
        quantity=Decimal("0.05"),
    )


def _limit_order() -> Order:
    """A 0.05 BTC limit buy at 100: 5 contracts at px 100."""
    return Order(
        order_id="clid1",
        instrument_id=PERP,
        order_type=SignalOrderType.LIMIT,
        side="buy",
        quantity=Decimal("0.05"),
        limit_price=Decimal("100"),
    )


def _submit(venue: FakeOkx, order: Order | None = None) -> OrderSubmission:
    return _adapter(venue).submit_order(order or _order())


def _declined(submission: OrderSubmission) -> bool:
    return (
        not submission.success
        and submission.decline_reason is OrderDeclineReason.VENUE_REJECTED
        and submission.exchange_order_id is None
    )


def test_an_answer_naming_the_order_is_accepted_without_a_lookup() -> None:
    venue = FakeOkx(_response(_accepted("venue-7")))

    submission = _submit(venue)

    assert submission.success and submission.exchange_order_id == "venue-7"
    assert venue.lookups() == 0


@pytest.mark.parametrize("status", [201, 299])
def test_a_success_body_under_any_2xx_status_is_accepted_without_a_lookup(status: int) -> None:
    venue = FakeOkx(_response(_accepted("venue-7"), status))

    submission = _submit(venue)

    assert submission.success and submission.exchange_order_id == "venue-7"
    assert venue.lookups() == 0


@pytest.mark.parametrize("status", [300, 400])
def test_a_success_body_under_an_error_status_is_settled_by_the_listing(status: int) -> None:
    venue = FakeOkx(_response(_accepted("venue-7"), status), [_response(_listed(ordId="venue-7"))])

    submission = _submit(venue)

    assert submission.success and submission.exchange_order_id == "venue-7"


def test_a_definite_4xx_refusal_is_declined_without_a_lookup() -> None:
    venue = FakeOkx(_response(_top_level("51000", "Parameter sz error"), 400))

    assert _declined(_submit(venue))
    assert venue.lookups() == 0


@pytest.mark.parametrize("status", [200, 400])
def test_a_refusal_text_is_okxs_code_and_message_without_the_order_id(status: int) -> None:
    body = _per_order("51008", "Insufficient balance")
    text = _submit(FakeOkx(_response(body, status), [_response(NOT_FOUND)] * 2)).error_message
    assert text is not None and text.endswith("sCode 51008: Insufficient balance")
    assert "clid1" not in text


@pytest.mark.parametrize(
    "body",
    [
        _per_order("51008", "Insufficient balance"),
        {"code": "0", "msg": "", "data": [{"clOrdId": "clid1", "ordId": "v1", "sCode": "51008"}]},
    ],
)
def test_a_refusal_in_a_200_body_is_declined_once_no_order_is_listed(body: Body) -> None:
    """A per-order failure sCode is a refusal even when the row carries an ordId."""
    venue = FakeOkx(_response(body), [_response(NOT_FOUND)] * 2)

    submission = _submit(venue)

    assert _declined(submission)
    assert submission.error_message is not None and "51008" in submission.error_message


def test_a_refusal_in_a_200_body_adopts_an_order_okx_lists() -> None:
    """Tightening: the old adapter declined a 200-body refusal at once; a listed order wins."""
    venue = FakeOkx(_response(_per_order("51008")), [_response(_listed(ordId="venue-3"))])

    submission = _submit(venue)

    assert submission.success and submission.exchange_order_id == "venue-3"


NO_VERDICT_BODIES: list[Body] = [
    _top_level("50004"),
    _top_level("50001", "Service temporarily unavailable"),
    _top_level("50011", "Too Many Requests"),
    _per_order("51016", "Duplicated clOrdId"),
    _per_order("51149", "Order timed out"),
    {"code": "0", "msg": "", "data": []},
    {"code": "1", "msg": "", "data": []},
    {"code": "0", "msg": "", "data": [{"clOrdId": "clid1", "ordId": "", "sCode": "0"}]},
    {"code": "0", "msg": "", "data": [{"clOrdId": "clid1", "ordId": "  ", "sCode": "0"}]},
    {"code": "0", "msg": "", "data": [{"clOrdId": "clid1", "ordId": 12345, "sCode": "0"}]},
    {"code": "0", "msg": "", "data": ["notadict"]},
    # One order is placed, so a two-row answer is not that order's verdict.
    {"code": "1", "msg": "", "data": [{"clOrdId": "clid1", "ordId": "", "sCode": "51008"}] * 2},
    {"code": "2", "msg": "", "data": [{"clOrdId": "clid1", "ordId": "v1", "sCode": "0"}]},
    {"code": "51000", "msg": "", "data": [{"clOrdId": "clid1", "ordId": "v1", "sCode": "0"}]},
    {"msg": "no code"},
    "<html>gateway</html>",
]


@pytest.mark.parametrize("status", [200, 400])
@pytest.mark.parametrize("body", NO_VERDICT_BODIES)
def test_a_no_verdict_answer_is_held_while_no_order_is_listed(body: Body, status: int) -> None:
    """Kept from the old adapter: OKX's verdict is its body code, so a no-verdict code under HTTP
    400 (OKX sends 50004 that way) is held, never read as a definite 4xx."""
    venue = FakeOkx(_response(body, status), [_response(NOT_FOUND)] * 2)

    with pytest.raises(OrderStateUnknownError):
        _submit(venue)


@pytest.mark.parametrize("body", NO_VERDICT_BODIES)
def test_a_no_verdict_answer_adopts_the_listed_order(body: Body) -> None:
    venue = FakeOkx(_response(body), [_response(_listed(ordId="venue-9"))])

    submission = _submit(venue)

    assert submission.success and submission.exchange_order_id == "venue-9"


UNSETTLING_LOOKUPS: list[dict[str, object]] = [
    {"code": "0", "msg": "", "data": []},
    {"code": "50013", "msg": "System busy", "data": []},
    {"code": "50011", "msg": "Too Many Requests", "data": []},
    {"code": "0", "msg": "", "data": [{}]},
]


@pytest.mark.parametrize("lookup", UNSETTLING_LOOKUPS)
@pytest.mark.parametrize("place", [_top_level("50004"), _per_order("51008")])
def test_a_lookup_that_does_not_say_no_such_order_holds_the_order(
    place: dict[str, object], lookup: dict[str, object]
) -> None:
    """Only OKX's explicit 51603 is a definite absence; anything else may hide a live order."""
    venue = FakeOkx(_response(place), [_response(lookup)] * 3)

    with pytest.raises(OrderStateUnknownError):
        _submit(venue)


def test_every_request_waits_on_the_rate_limiter_first(monkeypatch: pytest.MonkeyPatch) -> None:
    venue = FakeOkx(_response(_top_level("50004")), [_response(_listed())])
    adapter = _adapter(venue)
    monkeypatch.setattr(adapter._rate_limiter, "acquire", lambda: venue.events.append("acquire"))

    assert adapter.submit_order(_order()).success

    requests_sent = [i for i, event in enumerate(venue.events) if event == "request"]
    assert len(requests_sent) >= 3
    assert all(i > 0 and venue.events[i - 1] == "acquire" for i in requests_sent)


def test_the_listing_read_names_the_instrument_and_the_client_order_id() -> None:
    venue = FakeOkx(_response(_top_level("50004")), [_response(NOT_FOUND)] * 2)

    with pytest.raises(OrderStateUnknownError):
        _submit(venue)

    reads = [params for method, path, params in venue.sent if (method, path) == ("GET", ORDER_PATH)]
    assert reads == [{"instId": INST_ID, "clOrdId": "clid1"}] * 2


PLACE_FAILURES: list[Reply] = [
    requests.exceptions.ReadTimeout("read timed out"),
    requests.exceptions.ConnectionError("connection reset by peer"),
    _response("bad gateway", 502),
]


@pytest.mark.parametrize("failure", PLACE_FAILURES)
def test_a_lost_answer_is_held_while_no_order_is_listed(failure: Reply) -> None:
    venue = FakeOkx(failure, [_response(NOT_FOUND)] * 2)

    with pytest.raises(OrderStateUnknownError):
        _submit(venue)


@pytest.mark.parametrize("failure", PLACE_FAILURES)
def test_a_lost_answer_adopts_the_listed_order(failure: Reply) -> None:
    venue = FakeOkx(failure, [_response(_listed())])

    submission = _submit(venue)

    assert submission.success and submission.exchange_order_id == "venue-1"


def test_a_place_post_that_never_connected_is_declined_unreachable() -> None:
    reason = NewConnectionError(None, "connection refused")
    venue = FakeOkx(requests.exceptions.ConnectionError(MaxRetryError(None, ORDER_PATH, reason)))

    submission = _submit(venue)

    assert not submission.success
    assert submission.decline_reason is OrderDeclineReason.VENUE_UNREACHABLE


@pytest.mark.parametrize(
    "row",
    [
        _listed(side="sell"),
        _listed(sz="6"),
        _listed(sz="4"),
        _listed(instId="ETH-USDT-SWAP"),
        _listed(sz=""),
    ],
)
def test_a_listed_order_unlike_the_one_sent_is_held(row: dict[str, object]) -> None:
    venue = FakeOkx(_response(_top_level("50004")), [_response(row)])

    with pytest.raises(OrderStateUnknownError):
        _submit(venue)


@pytest.mark.parametrize(
    "row",
    [_listed(clOrdId="other-client-id"), _listed(ordId=""), _listed(ordId="  ")],
)
def test_a_listed_order_under_another_client_id_or_without_a_venue_id_is_held(
    row: dict[str, object],
) -> None:
    venue = FakeOkx(_response(_top_level("50004")), [_response(row)])

    with pytest.raises(OrderStateUnknownError):
        _submit(venue)


@pytest.mark.parametrize("px", ["101", "", "100.5"])
def test_a_listed_order_at_another_price_than_the_limit_sent_is_held(px: str) -> None:
    venue = FakeOkx(_response(_top_level("50004")), [_response(_listed(px=px))])

    with pytest.raises(OrderStateUnknownError):
        _submit(venue, _limit_order())


@pytest.mark.parametrize("px", ["100", "100.0"])
def test_a_listed_order_at_the_limit_price_sent_is_adopted(px: str) -> None:
    venue = FakeOkx(_response(_top_level("50004")), [_response(_listed(px=px))])

    submission = _submit(venue, _limit_order())

    assert submission.success and submission.exchange_order_id == "venue-1"


@pytest.mark.parametrize(
    "lookup",
    [
        _response(_top_level("50001", "Service temporarily unavailable")),
        requests.exceptions.ReadTimeout("lookup timed out"),
    ],
)
def test_a_failed_lookup_holds_even_a_refused_order(lookup: Reply) -> None:
    venue = FakeOkx(_response(_per_order("51008")), [lookup] * 3)

    with pytest.raises(OrderStateUnknownError):
        _submit(venue)


def test_an_authentication_refusal_is_declined_once_no_order_is_listed() -> None:
    refused = _response({"code": "50113", "msg": "Invalid Sign", "data": []}, 401)
    venue = FakeOkx(refused, [_response(NOT_FOUND)] * 2)

    assert _declined(_submit(venue))


def test_an_authentication_refusal_adopts_an_order_okx_lists() -> None:
    refused = _response({"code": "50113", "msg": "Invalid Sign", "data": []}, 401)
    venue = FakeOkx(refused, [_response(_listed(ordId="venue-4"))])

    submission = _submit(venue)

    assert submission.success and submission.exchange_order_id == "venue-4"
    assert venue.lookups() == 1


def test_an_authentication_refusal_is_held_when_the_listing_fails() -> None:
    refused = _response({"code": "50113", "msg": "Invalid Sign", "data": []}, 401)
    venue = FakeOkx(refused, [_response(_top_level("50001", "Service unavailable"))] * 3)

    with pytest.raises(OrderStateUnknownError):
        _submit(venue)


def test_an_accepted_order_is_cancelled_by_its_venue_order_id() -> None:
    venue = FakeOkx(_response(_accepted("venue-7")))
    adapter = _adapter(venue)
    assert adapter.submit_order(_order()).exchange_order_id == "venue-7"
    cancelled = {"code": "0", "msg": "", "data": [{"ordId": "venue-7", "sCode": "0"}]}
    venue.replies[("POST", CANCEL_PATH)].append(_response(cancelled))

    assert adapter.cancel_order("clid1")
    assert venue.sent[-1] == ("POST", CANCEL_PATH, {"instId": INST_ID, "ordId": "venue-7"})


def test_every_listing_read_ends_by_the_one_settle_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each read takes 10 s and a 1-request-per-second rate limit makes each one wait first:
    the read is given only what is left of the deadline after that wait."""
    now = [0.0]
    read_ends: list[float] = []
    placed_at: list[float] = []
    read = BoundedCaller.call

    def advance(seconds: float) -> None:
        now[0] += seconds

    def timed_read(self, fn, timeout_seconds):
        read_ends.append(now[0] + timeout_seconds)
        advance(10.0)
        return read(self, fn, timeout_seconds)

    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    monkeypatch.setattr(time, "sleep", advance)
    monkeypatch.setattr(BoundedCaller, "call", timed_read)
    venue = FakeOkx(_response(_top_level("50004")), [_response(NOT_FOUND)] * 2)
    place = venue.post

    def timed_place(*args, **kwargs):
        placed_at.append(now[0])
        return place(*args, **kwargs)

    monkeypatch.setattr(venue, "post", timed_place)
    adapter = OKXExchangeAdapter(
        api_key="k",
        api_secret="s",
        passphrase="p",
        connection=OkxConnection(OKX_BASE_URL, 1),
        http_client=venue,
    )

    with pytest.raises(OrderStateUnknownError):
        adapter.submit_order(_order())

    assert venue.lookups() == 2
    assert read_ends[-2:] == [placed_at[0] + PLACE_SETTLE_DEADLINE_SECONDS] * 2


def test_an_order_held_as_unknown_is_cancelled_by_client_order_id() -> None:
    venue = FakeOkx(requests.exceptions.ReadTimeout("read timed out"), [_response(NOT_FOUND)] * 2)
    adapter = _adapter(venue)
    with pytest.raises(OrderStateUnknownError):
        adapter.submit_order(_order())
    cancelled = {"code": "0", "msg": "", "data": [{"clOrdId": "clid1", "sCode": "0"}]}
    venue.replies[("POST", CANCEL_PATH)].append(_response(cancelled))

    assert adapter.cancel_order("clid1")
    assert venue.sent[-1] == ("POST", CANCEL_PATH, {"instId": INST_ID, "clOrdId": "clid1"})


@pytest.mark.parametrize(("lookup", "cancelled"), [(NOT_FOUND, True), (_listed(), False)])
def test_a_refused_cancel_of_a_held_order_is_settled_by_the_client_order_id_lookup(
    lookup: dict[str, object], cancelled: bool
) -> None:
    """True only when OKX then reports no order under the clOrdId; a listed order may be live."""
    venue = FakeOkx(requests.exceptions.ReadTimeout("read timed out"), [_response(NOT_FOUND)] * 2)
    adapter = _adapter(venue)
    with pytest.raises(OrderStateUnknownError):
        adapter.submit_order(_order())
    refused = {"code": "1", "msg": "", "data": [{"clOrdId": "clid1", "sCode": "51400"}]}
    venue.replies[("POST", CANCEL_PATH)].append(_response(refused))
    venue.replies[("GET", ORDER_PATH)].append(_response(lookup))

    assert adapter.cancel_order("clid1") is cancelled


@pytest.mark.parametrize(
    "lookup",
    [
        requests.exceptions.ReadTimeout("lookup timed out"),
        _response({"code": "50013", "msg": "System busy", "data": []}),
        _response({"code": "0", "msg": "", "data": []}),
    ],
)
def test_a_refused_cancel_of_a_held_order_stays_false_when_the_lookup_cannot_settle(
    lookup: Reply,
) -> None:
    venue = FakeOkx(requests.exceptions.ReadTimeout("read timed out"), [_response(NOT_FOUND)] * 2)
    adapter = _adapter(venue)
    with pytest.raises(OrderStateUnknownError):
        adapter.submit_order(_order())
    refused = {"code": "1", "msg": "", "data": [{"clOrdId": "clid1", "sCode": "51400"}]}
    venue.replies[("POST", CANCEL_PATH)].append(_response(refused))
    venue.replies[("GET", ORDER_PATH)].extend([lookup] * 4)

    assert adapter.cancel_order("clid1") is False


def test_startup_recovery_reads_the_client_order_id_on_the_instrument() -> None:
    venue = FakeOkx(
        requests.exceptions.ReadTimeout("unused"), [_response(_listed(ordId="venue-5"))]
    )

    recovered = _adapter(venue).get_order_by_client_id(PERP, "clid1")

    assert recovered is not None and recovered.exchange_order_id == "venue-5"
    assert venue.sent[-1] == ("GET", ORDER_PATH, {"instId": INST_ID, "clOrdId": "clid1"})
