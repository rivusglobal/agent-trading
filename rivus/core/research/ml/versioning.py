"""Shared helpers for model version tagging across trainers."""

from __future__ import annotations

import re


def sanitize_label_token(label_type: str) -> str:
    token = re.sub(r"[^A-Za-z0-9_-]+", "-", label_type).strip("-")
    return token or "raw_return"


def build_model_version_tag(
    version_hash: str,
    label_type: str,
    training_end: str,
    model_version_prefix: str = "lgb",
) -> str:
    """Human-readable retrain tag; storage key semantics are unchanged."""
    label_token = sanitize_label_token(label_type)
    return f"{model_version_prefix}_{version_hash}({label_token})_{training_end}"
