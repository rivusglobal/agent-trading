"""Small value types and enums of ``rivus.core.trading``."""

from __future__ import annotations

from typing import NewType

#: A parent-held capability's name: opaque, declared by the framework (confirm) or by a venue's
#: descriptor.
CapabilityName = NewType("CapabilityName", str)
