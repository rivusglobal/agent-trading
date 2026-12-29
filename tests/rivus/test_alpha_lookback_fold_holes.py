"""Local lookback folding never under-reports a depth across paths that may skip statements."""

import pytest

from rivus.core.research.features.alpha.lookback import (
    RequestedLookbacks,
    get_bars_lookback_depths_from_source,
)

_TEMPLATE = """
class F(AlphaFamily):
    def compute(self, context):
{body}
        return context.get_bars("x", lookback=n)
"""


def _depths(body: str) -> RequestedLookbacks:
    indented = "\n".join("        " + line for line in body.strip().splitlines())
    return get_bars_lookback_depths_from_source(_TEMPLATE.format(body=indented))


_SKIPPABLE_BINDINGS = [
    # for/while ... else: a `break` skips the else branch.
    "k = 5000\nfor i in items:\n    if i:\n        break\nelse:\n    k = 5",
    "k = 5000\nwhile cond():\n    break\nelse:\n    k = 5",
    # try body that raises partway; the handler swallows it.
    "k = 5\ntry:\n    k = 5000\n    risky()\n    k = 5\nexcept ValueError:\n    pass",
    # try ... else is skipped when the body raises into a handler.
    "k = 5000\ntry:\n    risky()\nexcept ValueError:\n    pass\nelse:\n    k = 5",
    # a with-body that suppresses an exception skips the rest of the body.
    "k = 5000\nwith contextlib.suppress(Exception):\n    risky()\n    k = 5",
    "k = 5\nwith contextlib.suppress(Exception):\n    k = 5000\n    risky()\n    k = 5",
    # plain alternatives disagree.
    "if cond():\n    k = 5000\nelse:\n    k = 5",
]


@pytest.mark.parametrize("binding", _SKIPPABLE_BINDINGS)
@pytest.mark.parametrize(
    "use", ["n = k", "n = 6000 - k", "n = 5000 // k", "n = 6000\nn -= k", "n = 2 * k"]
)
def test_name_whose_value_depends_on_the_path_is_unresolved(binding: str, use: str) -> None:
    depths = _depths(binding + "\n" + use)
    assert depths.folded == ()
    assert depths.unresolved == ("n",)


@pytest.mark.parametrize(
    "body",
    [
        "for i in items:\n    if i:\n        break\nelse:\n    n = 5",
        "try:\n    risky()\nexcept ValueError:\n    pass\nelse:\n    n = 5",
        "with contextlib.suppress(Exception):\n    risky()\n    n = 5",
        "k = 1\nwhile (n := k) < 100:\n    k = 5000",
    ],
)
def test_binding_made_only_on_a_skippable_path_is_unresolved(body: str) -> None:
    depths = _depths(body)
    assert depths.folded == ()
    assert depths.unresolved == ("n",)


@pytest.mark.parametrize(
    "body",
    [
        "n = 5000\ntry:\n    risky()\n    x = (n := 5)\nexcept ValueError:\n    pass",
        "n = 5000\ntry:\n    risky()\nexcept ValueError:\n    pass\nelse:\n    x = (n := 5)",
        "n = 5000\nwith contextlib.suppress(Exception):\n    risky()\n    x = (n := 5)",
        "n = 5000\nfor i in items:\n    if i:\n        break\nelse:\n    x = (n := 5)",
        "n = 5000\nwhile cond():\n    break\nelse:\n    x = (n := 5)",
        "n = 5000\nif cond():\n    x = (n := 5)\nelse:\n    pass",
        "n = 5000\nx = c and (n := 5)",
        "n = 5000\nif c or (n := 5):\n    pass",
        "n = 5000\nx = (n := 5) if c else 0",
        "m = 5000\nx = [(m := 5) for _ in xs]\nn = m",
    ],
)
def test_walrus_target_is_never_folded(body: str) -> None:
    depths = _depths(body)
    assert depths.folded == ()
    assert depths.unresolved == ("n",)


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ("n = 22", 22),
        ("window = 10\nn = window + 1", 11),
        ("n = 22\ntry:\n    risky()\nexcept ValueError:\n    pass", 22),
        ("n = 22\nwith ctx():\n    risky()", 22),
        ("n = 22\nfor i in items:\n    risky()\nelse:\n    risky()", 22),
        ("n = 5000\nfor i in items:\n    risky()\nelse:\n    n = 5", 5),
        ("n = 5000\nfor i in items:\n    for j in i:\n        break\nelse:\n    n = 5", 5),
        ("if cond():\n    n = 22\nelse:\n    n = 22", 22),
    ],
)
def test_straight_line_and_untouched_bindings_still_fold(body: str, expected: int) -> None:
    depths = _depths(body)
    assert depths.folded == (expected,)
    assert depths.unresolved == ()
