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


@pytest.mark.parametrize(
    "source",
    [
        (
            "import pyarrow as pa\n"
            "\n"
            "_BLOCK_CACHE_SCHEMA = pa.schema([\n"
            '    ("chain", pa.string()),\n'
            '    ("block_number", pa.int64()),\n'
            "])\n"
        ),
        (
            "import pyarrow\n"
            "import pyarrow.parquet as pq\n"
            '_BLOCK_CACHE_SCHEMA = pyarrow.schema([("chain", pyarrow.string())])\n'
        ),
        (
            "from pyarrow import schema as pa_schema\n"
            "import pyarrow as pa\n"
            '_BLOCK_CACHE_SCHEMA = pa_schema([("chain", pa.string())])\n'
        ),
    ],
)
def test_tracked_pyarrow_schema_constants_are_not_flagged(tmp_path: Path, source: str) -> None:
    assert _scan(tmp_path, source, "pkg/block_cache.py") == []


@pytest.mark.parametrize(
    "source",
    [
        "FOO_CACHE_SCHEMA = {}\n",
        "FOO_CACHE_SCHEMA = []\n",
        "FOO_CACHE_SCHEMA = pa.schema([])\n",
        "import pyarrow as pa\npa = object()\nFOO_CACHE_SCHEMA = pa.schema([])\n",
        "import pyarrow as pa\npa.schema = dict\nFOO_CACHE_SCHEMA = pa.schema([])\n",
        "from pyarrow import schema\nschema = dict\nFOO_CACHE_SCHEMA = schema()\n",
    ],
)
def test_mutable_or_untracked_schema_bindings_remain_flagged(tmp_path: Path, source: str) -> None:
    assert _scan(tmp_path, source) == [("pkg.mod.FOO_CACHE_SCHEMA", "binding")]


@pytest.mark.parametrize(
    "source",
    [
        (
            "from types import MappingProxyType\n"
            'FOO_CACHE_PREFIX_BY_LEAGUE = MappingProxyType({"nba": "espn/nba/summary/"})\n'
        ),
        (
            "from types import MappingProxyType as MP\n"
            'FOO_CACHE_PREFIX_BY_LEAGUE = MP({"nba": "espn/nba/summary/"})\n'
        ),
        (
            "import types\n"
            'FOO_CACHE_PREFIX_BY_LEAGUE = types.MappingProxyType({"nba": "espn/nba/summary/"})\n'
        ),
        (
            "import types as t\n"
            'FOO_CACHE_PREFIX_BY_LEAGUE = t.MappingProxyType({"nba": "espn/nba/summary/"})\n'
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
            '    {"nba": MappingProxyType({"prefix": "espn/nba/", "rank": -1})}\n'
            ")\n"
        ),
        (
            "from types import MappingProxyType\n"
            "FOO_CACHE_RICH = MappingProxyType({\n"
            '    "tags": frozenset({"header", "plays"}),\n'
            '    "pair": tuple(("a", "b")),\n'
            '    "cond": (1, "x") if True else (2, "y"),\n'
            "})\n"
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
        ("_CACHE_DICT_VAR", "MappingProxyType(dict(_BACKING))"),
        ("_CACHE_DICT_CALL", "MappingProxyType(dict(get_shared()))"),
        ("_CACHE_UNPACK_DICT", "MappingProxyType({**_BACKING})"),
        ("_CACHE_UNPACK_MIXED", 'MappingProxyType({"a": 1, **_BACKING})'),
        ("_CACHE_UNPACK_CALL", "MappingProxyType({**get_cache()})"),
        ("_CACHE_DICT_KWARGS", "MappingProxyType(dict(**_BACKING))"),
        ("_CACHE_DICT_KWARGS_MIXED", "MappingProxyType(dict(a=1, **_BACKING))"),
        ("_CACHE_VAL_CALL", 'MappingProxyType({"a": get_list()})'),
        ("_CACHE_VAL_FROMKEYS", 'MappingProxyType({"a": dict.fromkeys(("x",), [])})'),
        ("_CACHE_VAL_METHOD", 'MappingProxyType({"a": [].copy()})'),
        ("_CACHE_VAL_LAMBDA", 'MappingProxyType({"a": (lambda: [])()})'),
        ("_CACHE_COMP_CALL", 'MappingProxyType({k: get_list() for k in ("a",)})'),
        ("_CACHE_COMP_VAR", "MappingProxyType({k: v for k, v in _items})"),
        ("_CACHE_DICT_LISTCOMP", "MappingProxyType(dict([(k, v) for k, v in _pairs]))"),
        ("_CACHE_DICT_ZIP", 'MappingProxyType(dict(zip(("a",), ([],))))'),
        ("_CACHE_VAL_VAR", 'MappingProxyType({"a": _buf})'),
        ("_CACHE_VAL_ATTR", 'MappingProxyType({"a": obj.state})'),
        ("_CACHE_VAL_BINOP", 'MappingProxyType({"a": [0] * 10})'),
        ("_CACHE_VAL_DICT_OR", 'MappingProxyType({"a": {} | {"x": 1}})'),
        ("_CACHE_VAL_SUBSCRIPT", 'MappingProxyType({"a": [[]][0]})'),
        ("_CACHE_VAL_WALRUS", 'MappingProxyType({"a": (x := [])})'),
        ("_CACHE_VAL_TUPLE_LIST", 'MappingProxyType({"a": (1, [2])})'),
        ("_CACHE_VAL_TUPLE_STAR", 'MappingProxyType({"a": (*_xs,)})'),
        ("_CACHE_VAL_FROZENSET_LIST", 'MappingProxyType({"a": frozenset([[]])})'),
        ("_CACHE_VAL_TUPLE_GEN", 'MappingProxyType({"a": tuple(x for x in ([],))})'),
        ("_CACHE_VAL_LIST", 'MappingProxyType({"a": []})'),
        ("_CACHE_VAL_DICT", 'MappingProxyType({"a": {}})'),
        ("_CACHE_VAL_SET", 'MappingProxyType({"a": set()})'),
        ("_CACHE_DICT_KW_LIST", "MappingProxyType(dict(a=[]))"),
        ("_CACHE_PAIR_LIST", 'MappingProxyType(dict([("a", [])]))'),
        ("_CACHE_NESTED_MUTABLE", 'MappingProxyType({"a": MappingProxyType({"b": []})})'),
        ("_CACHE_CALL_BACKING", "MappingProxyType(get_shared_dict())"),
    ],
)
def test_mapping_proxy_bypass_vectors_remain_flagged(tmp_path: Path, name: str, expr: str) -> None:
    source = f"from types import MappingProxyType\n{name} = {expr}\n"
    assert _scan(tmp_path, source) == [(f"pkg.mod.{name}", "binding")]


@pytest.mark.parametrize(
    "source",
    [
        'FOO_CACHE = MappingProxyType({"a": 1})\n',
        'MappingProxyType = dict\nFOO_CACHE = MappingProxyType({"a": 1})\n',
        (
            "from types import MappingProxyType\n"
            "MappingProxyType = dict\n"
            'FOO_CACHE = MappingProxyType({"a": 1})\n'
        ),
        (
            "from types import MappingProxyType\n"
            "if True:\n"
            "    MappingProxyType = dict\n"
            'FOO_CACHE = MappingProxyType({"a": 1})\n'
        ),
        'def MappingProxyType(x):\n    return x\nFOO_CACHE = MappingProxyType({"a": 1})\n',
        (
            "class _T:\n"
            "    MappingProxyType = dict\n"
            "types = _T()\n"
            'FOO_CACHE = types.MappingProxyType({"a": 1})\n'
        ),
        (
            "import types\n"
            "types.MappingProxyType = dict\n"
            'FOO_CACHE = types.MappingProxyType({"a": 1})\n'
        ),
        ('from .types import MappingProxyType\nFOO_CACHE = MappingProxyType({"a": 1})\n'),
        (
            "from types import MappingProxyType\n"
            "from other import *\n"
            'FOO_CACHE = MappingProxyType({"a": 1})\n'
        ),
        (
            "from types import MappingProxyType\n"
            "dict = custom_dict\n"
            'FOO_CACHE = MappingProxyType(dict(a="b"))\n'
        ),
        (
            "from types import MappingProxyType\n"
            "frozenset = list\n"
            'FOO_CACHE = MappingProxyType({"a": frozenset(("x",))})\n'
        ),
    ],
)
def test_shadowed_or_unimported_mapping_proxy_remains_flagged(tmp_path: Path, source: str) -> None:
    assert _scan(tmp_path, source) == [("pkg.mod.FOO_CACHE", "binding")]


def test_espn_cbb_summary_cache_module_has_zero_findings() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    target = repo_root / "rivus/adapters/espn/cbb_summary_cache.py"
    assert scan_module_caches(target, repo_root) == []
