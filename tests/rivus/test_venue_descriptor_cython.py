"""Behavioral and Cython-3.2.9 compilation checks for ``VenueDescriptorRegistry``."""

from __future__ import annotations

import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from rivus.adapters.espn.descriptor import ESPN_DESCRIPTOR
from rivus.core.contracts.venue import descriptor as descriptor_module
from rivus.core.contracts.venue.constant import VenueId
from rivus.core.contracts.venue.descriptor import VenueDescriptor, VenueDescriptorRegistry


def _minimal_descriptor(
    name: str,
    *,
    instrument_prefixes: frozenset[str],
    native_instrument_types: tuple[tuple[str, str], ...],
) -> VenueDescriptor:
    return replace(
        ESPN_DESCRIPTOR,
        venue_id=VenueId(name),
        instrument_prefixes=instrument_prefixes,
        native_instrument_types=native_instrument_types,
        closure_kind_feeds=(),
        source_feeds=(),
        request_buckets=(),
        instrument_conventions=(),
    )


def test_data_only_prefixes_excludes_typed_prefixes_and_skips_untyped_venues() -> None:
    untyped_venue = _minimal_descriptor(
        "untyped_venue",
        instrument_prefixes=frozenset({"untyped_feed"}),
        native_instrument_types=(),
    )
    mixed_venue = _minimal_descriptor(
        "mixed_venue",
        instrument_prefixes=frozenset({"traded_spot", "data_index", "data_mark"}),
        native_instrument_types=(("traded_spot", "SPOT"),),
    )
    fully_typed_venue = _minimal_descriptor(
        "fully_typed_venue",
        instrument_prefixes=frozenset({"traded_perp"}),
        native_instrument_types=(("traded_perp", "SWAP"),),
    )
    registry = VenueDescriptorRegistry(
        descriptors=(untyped_venue, mixed_venue, fully_typed_venue),
        config_exchanges=("backtest",),
    )

    assert registry.data_only_prefixes() == frozenset({"data_index", "data_mark"})


def test_venue_descriptor_compiles_with_cython(tmp_path: Path) -> None:
    pytest.importorskip("Cython")
    source_path = Path(descriptor_module.__file__).resolve()
    for idx, extra_flags in enumerate(([], ["-X", "annotation_typing=False"])):
        out_c = tmp_path / f"descriptor_{idx}.c"
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "cython",
                "-3",
                *extra_flags,
                "--no-c-in-traceback",
                str(source_path),
                "-o",
                str(out_c),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        assert out_c.is_file() and out_c.stat().st_size > 0
