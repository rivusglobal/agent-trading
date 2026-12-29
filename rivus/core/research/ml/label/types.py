"""Single source of truth for valid ML label types.

This module exists solely to hold ``_VALID_LABEL_TYPES`` so that the trainer,
the CLI handlers, and the ``__main__`` entrypoint all validate against one
identical frozenset rather than independently maintained copies.
"""

_VALID_LABEL_TYPES: frozenset[str] = frozenset(
    {
        "raw_return",
        "log_return",
        "binary",
        "cs_rank",
        "price_flips",
        "abs_return",
        "residual_cs_rank",
    }
)
