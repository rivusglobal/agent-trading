"""Blob listing as ``{name: last_modified}``, parsed straight from the List Blobs XML.

``ContainerClient.list_blobs`` builds a full model per blob: about 100 µs of CPU each, against
under 10 µs here. One request listing hundreds of series spent tens of seconds of the server's one
core (and its GC) on fields nobody read.
"""

from __future__ import annotations

import calendar
import html
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from typing import TYPE_CHECKING
from urllib.parse import unquote, urlencode

if TYPE_CHECKING:
    from azure.core import PipelineClient
    from azure.core.rest import HttpRequest, HttpResponse

_API_VERSION = "2021-08-06"
_MAX_AZURE_TIMEOUT_SECONDS = 30
_CONNECT_TIMEOUT_SECONDS = 5.0
_RFC1123_MONTHS = {
    "Jan": 1,
    "Feb": 2,
    "Mar": 3,
    "Apr": 4,
    "May": 5,
    "Jun": 6,
    "Jul": 7,
    "Aug": 8,
    "Sep": 9,
    "Oct": 10,
    "Nov": 11,
    "Dec": 12,
}


def _parse_last_modified(modified: str) -> float:
    """Parse Azure's RFC-1123 UTC timestamp without ``parsedate_to_datetime`` overhead."""
    if len(modified) == 29 and modified.endswith(" GMT") and modified[3] == ",":
        month = _RFC1123_MONTHS.get(modified[8:11])
        if month is not None:
            return float(
                calendar.timegm(
                    (
                        int(modified[12:16]),
                        month,
                        int(modified[5:7]),
                        int(modified[17:19]),
                        int(modified[20:22]),
                        int(modified[23:25]),
                        0,
                        0,
                        0,
                    )
                )
            )
    return parsedate_to_datetime(modified).timestamp()


@dataclass(frozen=True)
class BlobListPageOptions:
    """Optional Azure List Blobs query and timeout controls for one page."""

    marker: str = ""
    max_results: int | None = None
    timeout_seconds: float | None = None


@dataclass(frozen=True)
class BlobListPage:
    """One page of a List Blobs XML response."""

    entries: dict[str, float]
    next_marker: str | None = None


def _decode_xml_text(raw: bytes, *, url_encoded: bool = False) -> str:
    text = raw.decode("utf-8")
    if "&" in text:
        text = html.unescape(text)
    if url_encoded:
        text = unquote(text)
    return text


def _parse_list_blobs_xml_etree(
    content: bytes, ts_cache: dict[str, float]
) -> tuple[dict[str, float], str | None]:
    entries: dict[str, float] = {}
    root = ET.fromstring(content)
    blobs = root.find("Blobs")
    if blobs is not None:
        for blob in blobs:
            if blob.tag != "Blob":
                continue
            name = blob[0] if len(blob) > 0 and blob[0].tag == "Name" else blob.find("Name")
            assert name is not None and name.text is not None
            # The service percent-encodes a name that XML 1.0 cannot carry.
            text = unquote(name.text) if name.get("Encoded") == "true" else name.text
            props = (
                blob[1]
                if len(blob) > 1 and blob[1].tag == "Properties"
                else blob.find("Properties")
            )
            modified = props.findtext("Last-Modified") if props is not None else None
            assert modified is not None
            ts = ts_cache.get(modified)
            if ts is None:
                ts = _parse_last_modified(modified)
                ts_cache[modified] = ts
            entries[text] = ts
    next_marker = root.findtext("NextMarker") or None
    return entries, next_marker


_NEXT_MARKER_OPEN = b"<NextMarker>"
_NEXT_MARKER_CLOSE = b"</NextMarker>"
_SENTINEL = object()


def _extract_next_marker(content: bytes, pos: int) -> str | None | object:
    nm_start = content.find(_NEXT_MARKER_OPEN, pos)
    if nm_start < 0:
        return None
    nm_end = content.find(_NEXT_MARKER_CLOSE, nm_start + 12)
    if nm_end < 0:
        return _SENTINEL
    marker_b = content[nm_start + 12 : nm_end]
    return _decode_xml_text(marker_b) if marker_b else None


def _scan_blobs_block(
    content: bytes, blobs_start: int, blobs_end: int, ts_cache: dict[str, float]
) -> dict[str, float] | None:
    entries: dict[str, float] = {}
    pos = blobs_start + 7
    while True:
        blob_start = content.find(b"<Blob>", pos, blobs_end)
        if blob_start < 0:
            return entries
        blob_end = content.find(b"</Blob>", blob_start + 6, blobs_end)
        if blob_end < 0:
            return None
        pos = blob_end + 7

        name_tag = content.find(b"<Name", blob_start + 6, blob_end)
        if name_tag < 0:
            raise ValueError("List Blobs XML <Blob> missing <Name>")
        name_gt = content.find(b">", name_tag + 5, blob_end)
        name_end = content.find(b"</Name>", name_gt + 1, blob_end) if name_gt >= 0 else -1
        if name_gt < 0 or name_end < 0:
            return None
        attrs = content[name_tag + 5 : name_gt]
        is_encoded = b'Encoded="true"' in attrs or b"Encoded='true'" in attrs
        name_text = _decode_xml_text(content[name_gt + 1 : name_end], url_encoded=is_encoded)

        mod_start = content.find(b"<Last-Modified>", blob_start + 6, blob_end)
        if mod_start < 0:
            raise ValueError("List Blobs XML <Blob> missing <Last-Modified>")
        mod_end = content.find(b"</Last-Modified>", mod_start + 15, blob_end)
        if mod_end < 0:
            return None
        modified = content[mod_start + 15 : mod_end].decode("ascii")
        ts = ts_cache.get(modified)
        if ts is None:
            ts = _parse_last_modified(modified)
            ts_cache[modified] = ts
        entries[name_text] = ts


def _parse_list_blobs_xml(
    content: bytes, ts_cache: dict[str, float]
) -> tuple[dict[str, float], str | None]:
    """Parse List Blobs XML without allocating an ``ElementTree`` DOM per page."""
    blobs_start = content.find(b"<Blobs>")
    if blobs_start < 0:
        if b"<Blob>" in content or b"<Blob " in content:
            return _parse_list_blobs_xml_etree(content, ts_cache)
        marker = _extract_next_marker(content, 0)
        if marker is _SENTINEL:
            return _parse_list_blobs_xml_etree(content, ts_cache)
        return {}, marker if isinstance(marker, str) else None

    blobs_end = content.find(b"</Blobs>", blobs_start + 7)
    if blobs_end < 0 or content.find(b"<Blob ", blobs_start + 7, blobs_end) >= 0:
        return _parse_list_blobs_xml_etree(content, ts_cache)

    entries = _scan_blobs_block(content, blobs_start, blobs_end, ts_cache)
    if entries is None:
        return _parse_list_blobs_xml_etree(content, ts_cache)
    marker = _extract_next_marker(content, blobs_end + 8)
    if marker is _SENTINEL:
        return _parse_list_blobs_xml_etree(content, ts_cache)
    return entries, marker if isinstance(marker, str) else None


def _list_blob_entries_page(
    client: PipelineClient[HttpRequest, HttpResponse],
    container_url: str,
    prefix: str,
    options: BlobListPageOptions,
    ts_cache: dict[str, float],
) -> BlobListPage:
    from azure.core.exceptions import HttpResponseError
    from azure.core.rest import HttpRequest

    query: dict[str, str] = {"restype": "container", "comp": "list", "prefix": prefix}
    if options.marker:
        query["marker"] = options.marker
    if options.max_results is not None:
        query["maxresults"] = str(options.max_results)
    if options.timeout_seconds is not None:
        azure_timeout = max(1, min(_MAX_AZURE_TIMEOUT_SECONDS, int(options.timeout_seconds)))
        query["timeout"] = str(azure_timeout)
    request = HttpRequest(
        "GET", f"{container_url}?{urlencode(query)}", headers={"x-ms-version": _API_VERSION}
    )
    if options.timeout_seconds is None:
        response = client.send_request(request)
    else:
        response = client.send_request(
            request,
            connection_timeout=min(_CONNECT_TIMEOUT_SECONDS, options.timeout_seconds),
            read_timeout=max(1.0, options.timeout_seconds),
        )
    if response.status_code != 200:
        raise HttpResponseError(response=response)
    entries, next_marker = _parse_list_blobs_xml(response.content, ts_cache)
    return BlobListPage(entries=entries, next_marker=next_marker)


def list_blob_entries_page(
    client: PipelineClient[HttpRequest, HttpResponse],
    container_url: str,
    prefix: str,
    options: BlobListPageOptions | None = None,
) -> BlobListPage:
    """One page of ``container_url`` blobs under ``prefix``."""
    return _list_blob_entries_page(
        client,
        container_url,
        prefix,
        BlobListPageOptions() if options is None else options,
        {},
    )


def list_blob_entries(
    client: PipelineClient[HttpRequest, HttpResponse], container_url: str, prefix: str
) -> dict[str, float]:
    """Every blob of ``container_url`` under ``prefix``, following continuation markers."""
    entries: dict[str, float] = {}
    ts_cache: dict[str, float] = {}
    marker = ""
    while True:
        page = _list_blob_entries_page(
            client, container_url, prefix, BlobListPageOptions(marker=marker), ts_cache
        )
        entries.update(page.entries)
        if not page.next_marker:
            return entries
        marker = page.next_marker
