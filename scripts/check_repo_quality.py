#!/usr/bin/env python3
"""Standalone repository quality checks for AST, Markdown, Mermaid, plugins, and skills.

Pure Python 3.13 standard library, runnable offline. Exit code 0 on PASS, 1 on FAIL.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote

REPO_ROOT = Path(__file__).resolve().parents[1]
PYTHON_SCAN_DIRS = ("rivus", "rivus_sdk")
MARKDOWN_SCAN_DIRS = ("docs", "scoreboard", "skills")
BROAD_EXCEPTIONS = frozenset({"Exception", "BaseException"})

_FENCE_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
_INLINE_CODE_RE = re.compile(r"(`+).*?\1")
_MD_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
_HTML_REF_RE = re.compile(r"""<(?:img|a)\b[^>]*?\b(?:src|href)=["']([^"']+)["']""", re.IGNORECASE)
_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*:")


@dataclass(frozen=True)
class Finding:
    path: str
    line: int
    rule: str
    message: str

    def format(self) -> str:
        return f"{self.path}:{self.line}: [{self.rule}] {self.message}"


@dataclass(frozen=True)
class _PluginSpec:
    rel_path: str
    required_strings: tuple[str, ...]
    owner_key: str
    path_keys: tuple[str, ...]
    is_marketplace: bool = False


_PLUGIN_SPECS: tuple[_PluginSpec, ...] = (
    _PluginSpec(
        "plugin.json",
        ("name", "version", "description", "license", "skills"),
        "author",
        ("skills",),
    ),
    _PluginSpec(
        ".claude-plugin/plugin.json",
        ("name", "version", "description", "license"),
        "author",
        ("skills", "commands", "agents", "hooks"),
    ),
    _PluginSpec(
        ".codex-plugin/plugin.json",
        ("name", "version", "description", "license", "skills"),
        "author",
        ("skills",),
    ),
    _PluginSpec(".claude-plugin/marketplace.json", ("name",), "owner", (), is_marketplace=True),
)


def _caught_names(exc_type: ast.expr) -> set[str]:
    nodes = exc_type.elts if isinstance(exc_type, ast.Tuple) else [exc_type]
    names: set[str] = set()
    for node in nodes:
        if isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, ast.Attribute):
            names.add(node.attr)
    return names


def _is_empty_handler(body: list[ast.stmt]) -> bool:
    if len(body) != 1:
        return False
    stmt = body[0]
    if isinstance(stmt, (ast.Pass, ast.Continue)):
        return True
    return (
        isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Constant)
        and stmt.value.value is Ellipsis
    )


def _inspect_ast(tree: ast.Module, rel: str) -> list[Finding]:
    findings: list[Finding] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Match):
            findings.append(
                Finding(rel, node.lineno, "CYTHON001", "match/case is unsupported by Cython 3.2.9")
            )
        elif isinstance(node, ast.TryStar):
            findings.append(
                Finding(rel, node.lineno, "CYTHON002", "except* is unsupported by Cython 3.2.9")
            )
        elif isinstance(node, ast.ExceptHandler):
            if node.type is None:
                findings.append(
                    Finding(rel, node.lineno, "EXC001", "bare except handler is forbidden")
                )
            elif _is_empty_handler(node.body) and (_caught_names(node.type) & BROAD_EXCEPTIONS):
                findings.append(
                    Finding(
                        rel, node.lineno, "EXC002", "empty broad except handler swallows failures"
                    )
                )
    return findings


def check_python_ast(root: Path) -> list[Finding]:
    """Check rivus/ and rivus_sdk/ AST for Cython 3.2.9 and bare/empty broad except rules."""
    findings: list[Finding] = []
    for pkg in PYTHON_SCAN_DIRS:
        pkg_dir = root / pkg
        if not pkg_dir.is_dir():
            continue
        for py_path in sorted(pkg_dir.rglob("*.py")):
            if "__pycache__" in py_path.parts:
                continue
            rel = py_path.relative_to(root).as_posix()
            try:
                tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=rel)
            except SyntaxError as exc:
                findings.append(
                    Finding(rel, exc.lineno or 1, "AST001", f"invalid Python syntax: {exc.msg}")
                )
                continue
            findings.extend(_inspect_ast(tree, rel))
    return findings


def _check_relative_target(
    root_resolved: Path, md_path: Path, rel: str, lineno: int, raw_target: str
) -> Finding | None:
    target = raw_target.strip()
    if target.startswith("<") and target.endswith(">"):
        target = target[1:-1].strip()
    elif target:
        target = target.split()[0]
    if not target or target.startswith("#") or _SCHEME_RE.match(target):
        return None
    clean = unquote(target.split("#", 1)[0].split("?", 1)[0])
    if not clean:
        return None
    candidate = (
        root_resolved / clean.lstrip("/") if clean.startswith("/") else md_path.parent / clean
    )
    resolved = candidate.resolve()
    if resolved.exists() and resolved.is_relative_to(root_resolved):
        return None
    return Finding(rel, lineno, "MD001", f"broken relative link target '{raw_target}'")


def _check_markdown_file(root_resolved: Path, md_path: Path, rel: str) -> list[Finding]:
    findings: list[Finding] = []
    fence_char: str | None = None
    fence_len, fence_lang, fence_start = 0, "", 0
    for lineno, line in enumerate(md_path.read_text(encoding="utf-8").splitlines(), start=1):
        match = _FENCE_RE.match(line)
        if match:
            marker, info = match.group(1), match.group(2)
            if fence_char is None and not (marker[0] == "`" and "`" in info):
                fence_char, fence_len, fence_start = marker[0], len(marker), lineno
                fence_lang = info.strip().split()[0].lower() if info.strip() else ""
                continue
            if (
                fence_char is not None
                and marker[0] == fence_char
                and len(marker) >= fence_len
                and not info.strip()
            ):
                fence_char, fence_lang = None, ""
                continue
        if fence_char is not None:
            if fence_lang == "mermaid" and "&quot;" in line:
                findings.append(
                    Finding(
                        rel, lineno, "MERMAID001", "fragile '&quot;' entity inside mermaid fence"
                    )
                )
            continue
        stripped = _INLINE_CODE_RE.sub("", line)
        for pattern in (_MD_LINK_RE, _HTML_REF_RE):
            for ref in pattern.finditer(stripped):
                finding = _check_relative_target(root_resolved, md_path, rel, lineno, ref.group(1))
                if finding is not None:
                    findings.append(finding)
    if fence_char is not None:
        findings.append(Finding(rel, fence_start, "MD002", "unclosed code fence"))
    return findings


def check_markdown(root: Path) -> list[Finding]:
    """Check Markdown files for broken relative links, unclosed fences, and Mermaid '&quot;'."""
    root_resolved = root.resolve()
    md_files: set[Path] = set(root.glob("*.md"))
    for subdir in MARKDOWN_SCAN_DIRS:
        if (root / subdir).is_dir():
            md_files.update((root / subdir).rglob("*.md"))
    findings: list[Finding] = []
    for md_path in sorted(p for p in md_files if p.is_file()):
        findings.extend(
            _check_markdown_file(root_resolved, md_path, md_path.relative_to(root).as_posix())
        )
    return findings


def _non_empty_str(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _check_manifest_path(
    root_resolved: Path, rel: str, field: str, value: object
) -> Finding | None:
    if not _non_empty_str(value):
        return Finding(rel, 1, "PLUGIN001", f"path field '{field}' must be a non-empty string")
    assert isinstance(value, str)
    resolved = (root_resolved / value).resolve()
    if resolved.exists() and resolved.is_relative_to(root_resolved):
        return None
    return Finding(rel, 1, "PLUGIN001", f"referenced path '{value}' in '{field}' missing")


def _check_marketplace(root_resolved: Path, rel: str, plugins: object) -> list[Finding]:
    if not isinstance(plugins, list) or not plugins:
        return [Finding(rel, 1, "PLUGIN001", "marketplace 'plugins' must be a non-empty list")]
    findings: list[Finding] = []
    for idx, entry in enumerate(plugins):
        if not isinstance(entry, dict):
            findings.append(Finding(rel, 1, "PLUGIN001", f"plugins[{idx}] must be a JSON object"))
            continue
        for key in ("name", "source", "version", "description"):
            if not _non_empty_str(entry.get(key)):
                findings.append(
                    Finding(rel, 1, "PLUGIN001", f"plugins[{idx}].{key} must be non-empty")
                )
        if "source" in entry:
            err = _check_manifest_path(
                root_resolved, rel, f"plugins[{idx}].source", entry["source"]
            )
            if err is not None:
                findings.append(err)
    return findings


def _check_manifest(root: Path, root_resolved: Path, spec: _PluginSpec) -> list[Finding]:
    path = root / spec.rel_path
    if not path.is_file():
        return [Finding(spec.rel_path, 1, "PLUGIN001", "plugin manifest is missing")]
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return [Finding(spec.rel_path, exc.lineno, "PLUGIN001", f"invalid JSON: {exc.msg}")]
    if not isinstance(data, dict):
        return [Finding(spec.rel_path, 1, "PLUGIN001", "manifest root must be a JSON object")]
    findings: list[Finding] = []
    for key in spec.required_strings:
        if not _non_empty_str(data.get(key)):
            findings.append(
                Finding(spec.rel_path, 1, "PLUGIN001", f"required key '{key}' missing or empty")
            )
    owner = data.get(spec.owner_key)
    if not isinstance(owner, dict) or not _non_empty_str(owner.get("name")):
        findings.append(
            Finding(
                spec.rel_path, 1, "PLUGIN001", f"required '{spec.owner_key}.name' missing or empty"
            )
        )
    for key in spec.path_keys:
        if key in data:
            err = _check_manifest_path(root_resolved, spec.rel_path, key, data[key])
            if err is not None:
                findings.append(err)
    if spec.is_marketplace:
        findings.extend(_check_marketplace(root_resolved, spec.rel_path, data.get("plugins")))
    return findings


def _parse_frontmatter(lines: list[str], rel: str) -> tuple[dict[str, str], list[Finding]]:
    if not lines or lines[0].strip() != "---":
        return {}, [Finding(rel, 1, "SKILL002", "SKILL.md must start with YAML frontmatter '---'")]
    close_idx = next((i for i in range(1, len(lines)) if lines[i].strip() == "---"), None)
    if close_idx is None:
        return {}, [
            Finding(rel, 1, "SKILL002", "unclosed YAML frontmatter (missing closing '---')")
        ]
    fields: dict[str, str] = {}
    findings: list[Finding] = []
    current_key: str | None = None
    for idx in range(1, close_idx):
        raw = lines[idx]
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        if raw[0].isspace():
            if current_key is None:
                findings.append(
                    Finding(rel, idx + 1, "SKILL002", "unexpected indented frontmatter line")
                )
            else:
                fields[current_key] = f"{fields[current_key]} {raw.strip()}".strip()
            continue
        if ":" not in raw:
            findings.append(Finding(rel, idx + 1, "SKILL002", "malformed frontmatter line"))
            current_key = None
            continue
        key, _, val = raw.partition(":")
        key, val = key.strip(), val.strip().strip("'\"")
        fields[key] = "" if val in (">", "|", ">-", "|-") else val
        current_key = key
    return fields, findings


def check_plugins_and_skills(root: Path) -> list[Finding]:
    """Validate plugin JSON manifests and skills/*/SKILL.md frontmatter."""
    root_resolved = root.resolve()
    findings: list[Finding] = []
    for spec in _PLUGIN_SPECS:
        findings.extend(_check_manifest(root, root_resolved, spec))
    skills_dir = root / "skills"
    if not skills_dir.is_dir():
        return [*findings, Finding("skills", 1, "SKILL001", "skills directory is missing")]
    skill_dirs = sorted(
        p for p in skills_dir.iterdir() if p.is_dir() and not p.name.startswith(".")
    )
    if not skill_dirs:
        return [
            *findings,
            Finding("skills", 1, "SKILL001", "no skill directories found under skills/"),
        ]
    for skill_dir in skill_dirs:
        skill_md = skill_dir / "SKILL.md"
        rel = skill_md.relative_to(root).as_posix()
        if not skill_md.is_file():
            findings.append(Finding(rel, 1, "SKILL001", "missing SKILL.md"))
            continue
        fields, fm_errors = _parse_frontmatter(
            skill_md.read_text(encoding="utf-8").splitlines(), rel
        )
        findings.extend(fm_errors)
        if fm_errors:
            continue
        if fields.get("name") != skill_dir.name:
            findings.append(
                Finding(
                    rel,
                    1,
                    "SKILL003",
                    f"frontmatter name '{fields.get('name', '')}' must match '{skill_dir.name}'",
                )
            )
        if not fields.get("description"):
            findings.append(
                Finding(rel, 1, "SKILL004", "frontmatter description must be non-empty")
            )
    return findings


def run_all_checks(root: Path = REPO_ROOT) -> list[Finding]:
    """Run every repository quality check and return sorted findings."""
    findings = [*check_python_ast(root), *check_markdown(root), *check_plugins_and_skills(root)]
    return sorted(findings, key=lambda f: (f.path, f.line, f.rule, f.message))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run standalone repository quality checks.")
    parser.add_argument("--root", type=Path, default=REPO_ROOT, help="Repository root to inspect.")
    args = parser.parse_args(argv)
    findings = run_all_checks(args.root)
    if not findings:
        sys.stdout.write("repo-quality: PASS\n")
        return 0
    for finding in findings:
        sys.stderr.write(f"{finding.format()}\n")
    sys.stderr.write(f"repo-quality: FAIL ({len(findings)} findings)\n")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
