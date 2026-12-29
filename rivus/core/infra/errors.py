"""Errors of ``rivus.core.infra``."""

from __future__ import annotations


class SecretLoadError(Exception):
    """Provider-neutral wrapper for a failed secret fetch."""


class SecretNotFoundError(SecretLoadError):
    """Provider-neutral wrapper for an absent OR unprovisioned secret.

    Every provider reader raises this for BOTH its platform's not-found signal and
    its platform's "container exists, no real value" signal.
    """


class WrongTypeValueError(TypeError, ValueError):
    """An argument or field has the wrong type; callers catching ``ValueError`` still see it."""


class WrongTypeRuntimeError(TypeError, RuntimeError):
    """A payload has the wrong type; callers catching ``RuntimeError`` still see it."""
