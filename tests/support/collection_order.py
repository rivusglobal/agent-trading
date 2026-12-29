"""Sort pytest's positional args so each directory is collected as ONE node.

pytest 9 binds a ``conftest.py``'s fixtures to the first ``Directory``/``Package``
node collected for that directory (``FixtureManager._pending_conftests.pop`` in
``_pytest/fixtures.py``). Interleaved arguments such as::

    tests/rivus/a.py tests/b.py tests/rivus/c.py

make pytest build TWO ``Package rivus`` nodes; the second gets none of
``tests/rivus/conftest.py``'s fixtures, autouse included. Its tests then run
with no fake job store, no auth stub, no worldview seed — and fail on a
blocked real store call. Lexicographic order keeps every
directory's arguments contiguous, which is what ``scripts/test_smart.py``
already does; this makes any other invocation behave the same way.
"""

from __future__ import annotations

import pytest


@pytest.hookimpl(tryfirst=True)
def pytest_collection(session: pytest.Session) -> None:
    session.config.args.sort()
