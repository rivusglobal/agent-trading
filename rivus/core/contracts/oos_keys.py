"""Stored key names of an alpha's IS/OOS window and family.

Spelled here because ``rivus.core`` cannot import the higher-layer owner, which
re-exports them; ``tests/architecture/test_oos_window_single_owner.py`` allows only
these two places.
"""

from __future__ import annotations

from enum import StrEnum


class WindowField(StrEnum):
    """The closed set of launch date fields a tier history limit can refuse."""

    START_DATE = "start_date"
    END_DATE = "end_date"
    IS_START = "is_start"
    IS_END = "is_end"
    OOS_START = "oos_start"
    OOS_END = "oos_end"


class PhaseUniverseField(StrEnum):
    """The alpha-eval config keys holding each phase's resolved scored instruments."""

    IS_UNIVERSE = "is_universe"
    OOS_UNIVERSE = "oos_universe"


class FamilyField(StrEnum):
    """The stored keys that name an alpha family (the ref string and its module/class pair)."""

    ALPHA_FAMILY = "alpha_family"
    ALPHA_FAMILY_MODULE = "alpha_family_module"
    ALPHA_FAMILY_CLASS = "alpha_family_class"
