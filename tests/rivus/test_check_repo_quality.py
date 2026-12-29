"""Behavioral tests for standalone repository quality checks and offline example CLIs."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.check_repo_quality import (
    REPO_ROOT,
    check_markdown,
    check_plugins_and_skills,
    check_python_ast,
    main,
    run_all_checks,
)


def _write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _write_valid_plugins_and_skill(root: Path) -> None:
    _write(
        root / "plugin.json",
        json.dumps(
            {
                "name": "demo",
                "version": "0.1.0",
                "description": "Demo plugin",
                "license": "PolyForm-Noncommercial-1.0.0",
                "author": {"name": "Contributors"},
                "skills": "./skills/",
            }
        ),
    )
    _write(
        root / ".claude-plugin" / "plugin.json",
        json.dumps(
            {
                "name": "demo",
                "version": "0.1.0",
                "description": "Demo plugin",
                "license": "PolyForm-Noncommercial-1.0.0",
                "author": {"name": "Contributors"},
            }
        ),
    )
    _write(
        root / ".codex-plugin" / "plugin.json",
        json.dumps(
            {
                "name": "demo",
                "version": "0.1.0",
                "description": "Demo plugin",
                "license": "PolyForm-Noncommercial-1.0.0",
                "author": {"name": "Contributors"},
                "skills": "./skills/",
            }
        ),
    )
    _write(
        root / ".claude-plugin" / "marketplace.json",
        json.dumps(
            {
                "name": "demo",
                "owner": {"name": "Contributors"},
                "plugins": [
                    {
                        "name": "demo",
                        "source": "./",
                        "version": "0.1.0",
                        "description": "Demo plugin",
                    }
                ],
            }
        ),
    )
    _write(
        root / "skills" / "demo-skill" / "SKILL.md",
        "---\nname: demo-skill\ndescription: Run a deterministic check.\n---\n\n# Demo\n",
    )


def test_python_ast_accepts_clean_code_and_rejects_cython_and_broad_except(tmp_path: Path) -> None:
    _write(
        tmp_path / "rivus" / "clean.py",
        "\n".join(
            [
                "def parse(x: str) -> int:",
                "    try:",
                "        return int(x)",
                "    except ValueError:",
                "        pass",
                "    return 0",
            ]
        )
        + "\n",
    )
    assert check_python_ast(tmp_path) == []

    _write(
        tmp_path / "rivus" / "bad_match.py",
        "\n".join(
            [
                "def f(x: int) -> int:",
                "    match x:",
                "        case 1:",
                "            return 1",
                "    return 0",
            ]
        )
        + "\n",
    )
    _write(
        tmp_path / "rivus_sdk" / "bad_trystar.py",
        "\n".join(
            [
                "def g() -> None:",
                "    try:",
                "        raise ValueError('x')",
                "    except* ValueError:",
                "        return",
            ]
        )
        + "\n",
    )
    _write(
        tmp_path / "rivus" / "bad_except.py",
        "\n".join(
            [
                "def h() -> None:",
                "    try:",
                "        int('a')",
                "    except:",
                "        return",
                "    try:",
                "        int('b')",
                "    except Exception:",
                "        pass",
            ]
        )
        + "\n",
    )

    rules = {(f.path, f.rule) for f in check_python_ast(tmp_path)}
    assert ("rivus/bad_match.py", "CYTHON001") in rules
    assert ("rivus_sdk/bad_trystar.py", "CYTHON002") in rules
    assert ("rivus/bad_except.py", "EXC001") in rules
    assert ("rivus/bad_except.py", "EXC002") in rules


def test_markdown_checks_links_mermaid_entities_and_unclosed_fences(tmp_path: Path) -> None:
    _write(tmp_path / "docs" / "guide.md", "# Guide\n")
    _write(tmp_path / "docs" / "logo.svg", "<svg/>")
    _write(
        tmp_path / "README.md",
        "\n".join(
            [
                "# Title",
                '<img src="docs/logo.svg" alt="logo">',
                "See [guide](docs/guide.md#top) and [anchor](#title).",
                "External [web](https://example.com) and [mail](mailto:a@b.c).",
                "Inline `[not a link](missing.md)` is ignored.",
                "```markdown",
                "[also ignored](missing.md)",
                "```",
                "```mermaid",
                'flowchart TD\n    A["clean label"] --> B["next"]',
                "```",
            ]
        )
        + "\n",
    )
    assert check_markdown(tmp_path) == []

    _write(
        tmp_path / "docs" / "broken.md",
        "\n".join(
            [
                "[missing](../no_such_file.md)",
                '<img src="../missing.svg">',
                "```mermaid",
                'flowchart TD\n    A["&quot;bad&quot;"]',
                "```",
                "```python",
                "x = 1",
            ]
        )
        + "\n",
    )

    findings = check_markdown(tmp_path)
    rules = [f.rule for f in findings]
    assert rules.count("MD001") == 2
    assert "MERMAID001" in rules
    assert "MD002" in rules


def test_plugins_and_skills_validate_manifests_paths_and_frontmatter(tmp_path: Path) -> None:
    _write_valid_plugins_and_skill(tmp_path)
    assert check_plugins_and_skills(tmp_path) == []

    _write(tmp_path / "plugin.json", "{not valid json")
    _write(
        tmp_path / ".codex-plugin" / "plugin.json",
        json.dumps(
            {
                "name": "demo",
                "version": "0.1.0",
                "description": "Demo plugin",
                "license": "PolyForm-Noncommercial-1.0.0",
                "author": {"name": "Contributors"},
                "skills": "./missing-skills/",
            }
        ),
    )
    _write(
        tmp_path / ".claude-plugin" / "marketplace.json",
        json.dumps(
            {
                "name": "demo",
                "owner": {"name": "Contributors"},
                "plugins": [
                    {
                        "name": "demo",
                        "source": "./missing-plugin-dir",
                        "version": "0.1.0",
                        "description": "Demo plugin",
                    }
                ],
            }
        ),
    )
    _write(
        tmp_path / "skills" / "demo-skill" / "SKILL.md",
        "---\nname: wrong-name\ndescription:\n---\n",
    )
    _write(tmp_path / "skills" / "no-frontmatter" / "SKILL.md", "# Missing frontmatter\n")

    findings = check_plugins_and_skills(tmp_path)
    pairs = {(f.path, f.rule) for f in findings}
    assert ("plugin.json", "PLUGIN001") in pairs
    assert (".codex-plugin/plugin.json", "PLUGIN001") in pairs
    assert (".claude-plugin/marketplace.json", "PLUGIN001") in pairs
    assert ("skills/demo-skill/SKILL.md", "SKILL003") in pairs
    assert ("skills/demo-skill/SKILL.md", "SKILL004") in pairs
    assert ("skills/no-frontmatter/SKILL.md", "SKILL002") in pairs


def test_repository_passes_all_quality_checks() -> None:
    assert run_all_checks(REPO_ROOT) == []
    assert main(["--root", str(REPO_ROOT)]) == 0


@pytest.mark.parametrize(
    "example_rel",
    [
        "examples/05_from_ai_hedge_fund.py",
        "examples/06_from_tradingagents.py",
        "examples/08_ask_a_model.py",
    ],
)
def test_offline_example_cli_exits_with_usage_and_no_traceback(
    tmp_path: Path, example_rel: str
) -> None:
    env = {
        k: v for k, v in os.environ.items() if k not in {"LLM_BASE_URL", "LLM_MODEL", "LLM_API_KEY"}
    }
    env["HOME"] = str(tmp_path)
    result = subprocess.run(
        [sys.executable, str(REPO_ROOT / example_rel)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert result.returncode == 1
    assert result.stderr.strip()
    assert "Traceback" not in result.stderr
    assert "FileNotFoundError" not in result.stderr
