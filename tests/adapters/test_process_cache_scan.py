"""Behavioral contract for ``rivus.adapters.local.process.process_cache_scan``."""

from __future__ import annotations

from pathlib import Path

import pytest

from rivus.adapters.local.process.process_cache_scan import scan_module_caches


def _scan(tmp_path: Path, source: str, rel_path: str = "pkg/mod.py") -> list[tuple[str, str]]:
    path = tmp_path / rel_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source, encoding="utf-8")
    return [(cache.qualified_name, cache.kind) for cache in scan_module_caches(path, tmp_path)]


def test_schema_constant_with_cache_infix_is_not_flagged(tmp_path: Path) -> None:
    source = (
        "import pyarrow as pa\n"
        "\n"
        "_BLOCK_CACHE_SCHEMA = pa.schema([\n"
        '    ("chain", pa.string()),\n'
        '    ("block_number", pa.int64()),\n'
        "])\n"
    )
    assert _scan(tmp_path, source, "pkg/block_cache.py") == []


@pytest.mark.parametrize(
    "source",
    [
        (
            "from types import MappingProxyType\n"
            'FOO_CACHE_PREFIX_BY_LEAGUE = MappingProxyType({"nba": "espn/nba/summary/"})\n'
        ),
        (
            "import types\n"
            'FOO_CACHE_PREFIX_BY_LEAGUE = types.MappingProxyType({"nba": "espn/nba/summary/"})\n'
        ),
        (
            "from collections.abc import Mapping\n"
            "from types import MappingProxyType\n"
            "from typing import Final\n"
            "LEAGUES = ('nba', 'cbb')\n"
            "FOO_CACHE_PREFIX_BY_LEAGUE: Final[Mapping[str, str]] = MappingProxyType(\n"
            '    {code: f"espn/{code}/summary/" for code in LEAGUES}\n'
            ")\n"
        ),
        (
            "from types import MappingProxyType\n"
            'FOO_CACHE_PREFIX_BY_LEAGUE = MappingProxyType(dict(nba="espn/nba/summary/"))\n'
        ),
        (
            "from types import MappingProxyType\n"
            'FOO_CACHE_PREFIX_BY_LEAGUE = MappingProxyType(dict([("nba", "espn/nba/summary/")]))\n'
        ),
        (
            "from types import MappingProxyType\n"
            "FOO_CACHE_NESTED = MappingProxyType(\n"
            '    {"nba": MappingProxyType({"prefix": "espn/nba/"})}\n'
            ")\n"
        ),
        (
            "from types import MappingProxyType\n"
            'FOO_CACHE_TAGS = MappingProxyType({"nba": frozenset({"header", "plays"})})\n'
        ),
    ],
)
def test_immutable_mapping_proxy_constants_are_not_flagged(tmp_path: Path, source: str) -> None:
    assert _scan(tmp_path, source) == []


def test_real_mutable_caches_and_backing_dicts_remain_flagged(tmp_path: Path) -> None:
    source = (
        "from types import MappingProxyType\n"
        "\n"
        "_CACHE = {}\n"
        "_DICT_CACHE = dict(a=1)\n"
        "_BACKING_CACHE = {}\n"
        "_VIEW_CACHE = MappingProxyType(_BACKING_CACHE)\n"
        "_BACKING = {}\n"
        "_CACHE_VIEW = MappingProxyType(_BACKING)\n"
    )
    assert _scan(tmp_path, source) == [
        ("pkg.mod._CACHE", "binding"),
        ("pkg.mod._DICT_CACHE", "binding"),
        ("pkg.mod._BACKING_CACHE", "binding"),
        ("pkg.mod._VIEW_CACHE", "binding"),
        ("pkg.mod._CACHE_VIEW", "binding"),
    ]


@pytest.mark.parametrize(
    ("name", "expr"),
    [
        ("_CACHE_WITH_LIST_VALUE", 'MappingProxyType({"a": []})'),
        ("_CACHE_WITH_DICT_VALUE", 'MappingProxyType({"a": {}})'),
        ("_CACHE_WITH_SET_VALUE", 'MappingProxyType({"a": set()})'),
        ("_CACHE_WITH_COMP_LIST", 'MappingProxyType({k: [] for k in ("a",)})'),
        ("_CACHE_WITH_TUPLE_LIST", 'MappingProxyType({"a": ([],)})'),
        ("_CACHE_WITH_DICT_CALL_LIST", "MappingProxyType(dict(a=[]))"),
        ("_CACHE_WITH_PAIR_LIST", 'MappingProxyType(dict([("a", [])]))'),
        ("_CACHE_WITH_NESTED_MUTABLE", 'MappingProxyType({"a": MappingProxyType({"b": []})})'),
        ("_CACHE_WITH_CALL_BACKING", "MappingProxyType(get_shared_dict())"),
    ],
)
def test_mapping_proxy_wrapping_mutable_values_or_call_remains_flagged(
    tmp_path: Path, name: str, expr: str
) -> None:
    source = f"from types import MappingProxyType\n{name} = {expr}\n"
    assert _scan(tmp_path, source) == [(f"pkg.mod.{name}", "binding")]


def test_espn_cbb_summary_cache_module_has_zero_findings() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    target = repo_root / "rivus/adapters/espn/cbb_summary_cache.py"
    assert scan_module_caches(target, repo_root) == []
