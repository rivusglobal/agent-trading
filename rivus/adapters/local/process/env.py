import os
from pathlib import Path


def ensure_localhost_no_proxy() -> None:
    """Make localhost HTTP calls bypass any configured proxy (a system proxy answers
    loopback with a silent 503).

    Appends only missing loopback tokens, keeping operator entries; external calls
    still honour the proxy. Call once at startup, before any httpx client exists.
    """
    loopback = ("localhost", "127.0.0.1", "::1")
    for key in ("NO_PROXY", "no_proxy"):
        existing = os.environ.get(key, "").strip()
        if not existing:
            os.environ[key] = ",".join(loopback)
            continue
        # Exact-token comparison (not substring) so e.g. "127.0.0.10" does not
        # falsely satisfy "127.0.0.1".
        tokens = {t.strip() for t in existing.split(",")}
        missing = [h for h in loopback if h not in tokens]
        if missing:
            os.environ[key] = existing + "," + ",".join(missing)


def git_primary_checkout_root(cwd: Path) -> Path | None:
    """Return the primary repo root when ``cwd`` is a linked git worktree."""
    git = cwd / ".git"
    if not git.is_file():
        return None
    first = git.read_text(encoding="utf-8").splitlines()[0].strip()
    prefix, sep, rest = first.partition(":")
    if not sep or prefix.lower() != "gitdir":
        return None
    gitdir = Path(rest.strip())
    if not gitdir.is_absolute():
        gitdir = (cwd / gitdir).resolve()
    if gitdir.parent.name != "worktrees" or gitdir.parent.parent.name != ".git":
        return None
    return gitdir.parent.parent.parent


def dotenv_paths(*, cwd: Path | None = None, home: Path | None = None) -> list[Path]:
    """Ordered dotenv files for ``load_env`` (later files do not override)."""
    root = Path.cwd() if cwd is None else cwd
    home_dir = Path.home() if home is None else home
    ordered = [home_dir / ".env", root / ".env"]
    primary = git_primary_checkout_root(root)
    if primary is not None:
        ordered.append(primary / ".env")
    seen: set[Path] = set()
    unique: list[Path] = []
    for path in ordered:
        key = path.resolve() if path.exists() else path
        if key in seen:
            continue
        seen.add(key)
        unique.append(path)
    return unique


def load_env() -> None:
    """Load env vars from ~/.env, then cwd .env, then the primary checkout's .env.

    ``override=False`` throughout: the process environment wins, then the earlier file.
    The primary checkout is read because linked worktrees do not copy gitignored files.
    """
    try:
        from dotenv import load_dotenv
    except ImportError:
        return  # python-dotenv not installed; rely on env vars being set externally

    for env_file in dotenv_paths():
        if env_file.exists():
            load_dotenv(dotenv_path=env_file, override=False)
