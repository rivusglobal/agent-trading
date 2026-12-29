"""``rivus.core`` exposes its subpackages only, not another module's names."""

from __future__ import annotations

import rivus.core
import rivus.core.infra.failures.capture


def test_core_does_not_forward_failure_module_names() -> None:
    assert not hasattr(rivus.core, "capture")
