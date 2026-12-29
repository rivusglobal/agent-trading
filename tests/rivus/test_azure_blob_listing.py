"""List Blobs XML read by ``BlobStorageBackend``: every page, service-encoded names, errors."""

from dataclasses import dataclass
from datetime import datetime, timezone
from unittest.mock import MagicMock
from urllib.parse import parse_qs, urlsplit

import pytest

from rivus.adapters.azure.storage import backend, service_client
from rivus.adapters.azure.storage.listing import (
    BlobListPage,
    BlobListPageOptions,
    list_blob_entries,
    list_blob_entries_page,
)

pytest.importorskip("azure.core")

_MODIFIED = "Mon, 14 Dec 2026 07:53:01 GMT"


def _page(names: list[str], marker: str) -> bytes:
    blobs = "".join(
        f"<Blob>{name}<Properties><Last-Modified>{_MODIFIED}</Last-Modified></Properties></Blob>"
        for name in names
    )
    return (
        '﻿<?xml version="1.0" encoding="utf-8"?><EnumerationResults>'
        f"<Blobs>{blobs}</Blobs><NextMarker>{marker}</NextMarker></EnumerationResults>"
    ).encode()


@dataclass
class _Response:
    content: bytes
    status_code: int = 200
    reason: str = "OK"


def _client(pages: dict[str, _Response]) -> MagicMock:
    """Serves one page per marker and records each request's prefix."""
    client = MagicMock()
    client.prefixes = []

    def send_request(request):
        query = parse_qs(urlsplit(request.url).query)
        client.prefixes.append(query["prefix"][0])
        return pages[query.get("marker", [""])[0]]

    client.send_request.side_effect = send_request
    return client


def test_every_page_is_read_and_encoded_names_are_decoded():
    client = _client(
        {
            "": _Response(_page(["<Name>bar/a b&amp;c</Name>"], "next!1")),
            "next!1": _Response(_page(['<Name Encoded="true">bar/x%01y</Name>'], "")),
        }
    )

    entries = list_blob_entries(client, "https://acct.example/container", "bar/")

    modified = datetime(2026, 12, 14, 7, 53, 1, tzinfo=timezone.utc).timestamp()
    assert entries == {"bar/a b&c": modified, "bar/x\x01y": modified}
    assert client.prefixes == ["bar/", "bar/"]


def test_a_refused_listing_raises_rather_than_reading_as_empty():
    from azure.core.exceptions import HttpResponseError

    client = _client({"": _Response(b"", status_code=403, reason="Forbidden")})

    with pytest.raises(HttpResponseError):
        list_blob_entries(client, "https://acct.example/container", "bar/")


def test_the_backend_lists_without_building_an_sdk_model_per_blob(monkeypatch):
    """Perf guard: the bound is zero ``list_blobs`` calls on the server's own client."""
    sdk = MagicMock()
    raw = _client({"": _Response(_page(["<Name>root/bar/a</Name>"], ""))})
    monkeypatch.setattr(backend, "get_blob_service_client", lambda url: sdk)
    monkeypatch.setattr(backend, "get_blob_list_client", lambda url: raw)

    entries = backend.BlobStorageBackend("c", "https://acct.example", "root").list_entries("bar/")

    assert list(entries) == ["bar/a"]
    assert raw.prefixes == ["root/bar/"]
    sdk.get_container_client.return_value.list_blobs.assert_not_called()


def test_parse_last_modified_fast_path_matches_rfc1123_and_falls_back():
    from rivus.adapters.azure.storage.listing import _parse_last_modified

    ts = _parse_last_modified("Mon, 14 Dec 2026 07:53:01 GMT")
    assert ts == datetime(2026, 12, 14, 7, 53, 1, tzinfo=timezone.utc).timestamp()

    leap = _parse_last_modified("Thu, 29 Feb 2024 23:59:59 GMT")
    assert leap == datetime(2024, 2, 29, 23, 59, 59, tzinfo=timezone.utc).timestamp()

    # Non-GMT offset falls back cleanly to email.utils.parsedate_to_datetime.
    fallback = _parse_last_modified("Mon, 14 Dec 2026 09:53:01 +0200")
    assert fallback == ts


def test_list_blob_entries_page_respects_marker_max_results_and_timeout():
    queries: list[dict[str, list[str]]] = []
    send_kwargs: list[dict[str, object]] = []

    def send_request(request, **kwargs):
        queries.append(parse_qs(urlsplit(request.url).query))
        send_kwargs.append(kwargs)
        return _Response(_page(["<Name>bar/a</Name>"], "next!2"))

    client = MagicMock()
    client.send_request.side_effect = send_request

    page = list_blob_entries_page(
        client,
        "https://acct.example/container",
        "bar/",
        BlobListPageOptions(marker="prev!1", max_results=500, timeout_seconds=8.0),
    )

    modified = datetime(2026, 12, 14, 7, 53, 1, tzinfo=timezone.utc).timestamp()
    assert page == BlobListPage(entries={"bar/a": modified}, next_marker="next!2")
    assert queries == [
        {
            "restype": ["container"],
            "comp": ["list"],
            "prefix": ["bar/"],
            "marker": ["prev!1"],
            "maxresults": ["500"],
            "timeout": ["8"],
        }
    ]
    assert send_kwargs == [{"connection_timeout": 5.0, "read_timeout": 8.0}]


def test_get_blob_list_client_uses_bounded_fast_retry(monkeypatch):
    from azure.storage.blob import ExponentialRetry

    service_client._BLOB_LIST_CLIENT_CACHE.clear()
    monkeypatch.setattr(service_client, "get_azure_credential", lambda: MagicMock())
    monkeypatch.setattr(service_client, "_blob_transport", lambda: MagicMock())

    pipeline = service_client.get_blob_list_client("https://acct.example")
    retry_policies = [
        p for p in pipeline._pipeline._impl_policies if isinstance(p, ExponentialRetry)
    ]
    assert len(retry_policies) == 1
    assert retry_policies[0].initial_backoff == 1
    assert retry_policies[0].increment_base == 2
    assert retry_policies[0].total_retries == 2
    service_client._BLOB_LIST_CLIENT_CACHE.clear()


def test_parse_list_blobs_xml_handles_entities_and_matches_etree(monkeypatch):
    from rivus.adapters.azure.storage import listing
    from rivus.adapters.azure.storage.listing import (
        _parse_list_blobs_xml,
        _parse_list_blobs_xml_etree,
    )

    xml_payload = (
        '\ufeff<?xml version="1.0" encoding="utf-8"?>'
        '<EnumerationResults ServiceEndpoint="https://acct.example/" ContainerName="c">'
        "<Blobs>"
        "<Blob><Name>bar/a&amp;b&lt;c&gt;.feather</Name>"
        "<Properties><Last-Modified>Mon, 14 Dec 2026 07:53:01 GMT</Last-Modified></Properties>"
        "</Blob>"
        "<Blob><Name>bar/q&quot;1&quot;&apos;s.feather</Name>"
        "<Properties><Last-Modified>Tue, 15 Dec 2026 00:00:00 GMT</Last-Modified></Properties>"
        "</Blob>"
        "</Blobs>"
        "<NextMarker>page&amp;2</NextMarker>"
        "</EnumerationResults>"
    ).encode()

    entries_fast, marker_fast = _parse_list_blobs_xml(xml_payload, {})
    entries_tree, marker_tree = _parse_list_blobs_xml_etree(xml_payload, {})
    assert entries_fast == entries_tree
    assert marker_fast == marker_tree == "page&2"
    assert list(entries_fast) == ["bar/a&b<c>.feather", 'bar/q"1"\'s.feather']

    monkeypatch.setattr(
        listing,
        "_parse_list_blobs_xml_etree",
        lambda *_a: pytest.fail("empty <Blobs /> must stay on zero-ElementTree fast path"),
    )
    empty_payload = (
        b'<?xml version="1.0" encoding="utf-8"?>'
        b"<EnumerationResults><Blobs /><NextMarker /></EnumerationResults>"
    )
    assert _parse_list_blobs_xml(empty_payload, {}) == ({}, None)
    empty_with_marker = (
        b'<?xml version="1.0" encoding="utf-8"?>'
        b"<EnumerationResults><Blobs /><NextMarker>next!3</NextMarker></EnumerationResults>"
    )
    assert _parse_list_blobs_xml(empty_with_marker, {}) == ({}, "next!3")
