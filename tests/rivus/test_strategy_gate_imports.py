"""The strategy source check refuses imports outside the allowed libraries."""

from __future__ import annotations

import pytest

from rivus.core.strategies.validation.ast_validator import validate_strategy_ast


@pytest.mark.parametrize(
    "source",
    [
        "import os\nos.system('x')",
        "import socket",
        "import subprocess",
        "from os import system",
        "import numpy as np, os",
        "def run():\n    import os",
    ],
)
def test_an_import_outside_the_allowed_libraries_is_refused(source: str) -> None:
    assert validate_strategy_ast(source) is not None
