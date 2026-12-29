"""User-id to partition-key encoding."""

from __future__ import annotations

# The store key allowlist (``rivus.core.infra.storage.store._KEY_RE``) accepts only
# ``[A-Za-z0-9_./-]``. User ids additionally permit ``@`` (e.g. email logins).
# Encode ``@`` as ``%40`` — ``%`` is not permitted in valid user ids so the
# encoding is injective (no two user_ids map to the same encoded form) and the
# round-trip is unambiguous.
_USER_ID_AT_ENCODED = "%40"

# Storage-blob prefix that scoped result_keys carry as their first segment.
_RESULT_KEY_PREFIX = "backtest_results"

# Partition names this module owns but that must never be a real user_id. The
# ``"system"`` name is rejected so no real user can be named "system" (there is
# no user-less/"system" backtest-result partition anymore — every result is
# owned by a real user); ``"backtest_results"`` is the result_key blob prefix.
# Encoding either as a user pk would collide a user's data with a reserved
# partition, so the encoder rejects them.
# ``"NEWS_STATUS"`` is the news feed's last-fetch status partition
# (``rivus.application.market_data.news.constant.STATUS_PARTITION``; a test pins the equality).
# ``CONFIRM_SETTLEMENT_PARTITION`` holds the confirm settlement sweeper's liveness row, which a
# confirm launch trusts: a user id equal to it would be handed the same pk (user ids may contain
# ``-``), so it is reserved too.
CONFIRM_SETTLEMENT_PARTITION = "confirm-settlement-sweeper"
_RESERVED_PK_NAMES = frozenset(
    {"system", _RESULT_KEY_PREFIX, "NEWS_STATUS", CONFIRM_SETTLEMENT_PARTITION}
)


def encode_user_id_for_pk(user_id: str) -> str:
    """Encode ``user_id`` into a Postgres partition-key fragment (``@`` -> ``%40``);
    ``meta["user_id"]`` is not mutated.

    An id containing ``%`` is rejected (``user%40evil.com`` would alias another tenant),
    as is one colliding with a reserved partition.
    """
    if user_id == "":
        raise ValueError("user_id must be non-empty to encode a partition key")
    if "%" in user_id:
        raise ValueError(
            f"user_id may not contain '%' (would collide with the @→%40 encoding): {user_id!r}"
        )
    if user_id in _RESERVED_PK_NAMES:
        raise ValueError(f"user_id may not be a reserved partition name: {user_id!r}")
    return user_id.replace("@", _USER_ID_AT_ENCODED)


def decode_user_id_from_pk(encoded: str) -> str:
    """Inverse of :func:`encode_user_id_for_pk`."""
    return encoded.replace(_USER_ID_AT_ENCODED, "@")


def user_id_from_scope(scope: str | None) -> str | None:
    """The owning ``user_id`` of a scoped subdir (``{user_id}/{worldview_id}/{job_id}``) or
    result key (``backtest_results/{user_id}/.../{ts}``), else ``None``.

    Persisting callers then require an explicit ``config.user_id``: there is no user-less
    partition (:func:`require_owner_user_id`).
    """
    if not scope:
        return None
    parts = scope.strip("/").split("/")
    # Full result_key: backtest_results / user_id / worldview_id / job_id / ts
    if len(parts) == 5 and parts[0] == _RESULT_KEY_PREFIX:
        return parts[1]
    # A 3-segment value is EITHER a scoped subdir (user_id / worldview_id /
    # job_id) OR an unscoped CLI full result_key (backtest_results / strategy /
    # ts). They are disambiguated solely by the first segment: only the CLI form
    # leads with the ``backtest_results`` blob prefix. This is unambiguous and
    # safe because ``encode_user_id_for_pk`` REJECTS ``"backtest_results"`` as a
    # user_id (reserved), so no real user can ever be named the blob prefix and
    # collide with the CLI form.
    if len(parts) == 3 and parts[0] != _RESULT_KEY_PREFIX:
        return parts[0]
    return None


_RESULT_WRITE_REQUIRES_OWNER_MSG = (
    "backtest result write requires an explicit user_id — pass --user-id or set "
    "config.user_id; the user-less 'system' partition has been removed"
)


def require_owner_user_id(scope: str | None, config_user_id: str | None) -> str:
    """Resolve the OWNING user_id for a backtest-result write, failing loud.

    There is no user-less partition: if neither source yields a non-empty
    user_id, this raises ``ValueError`` so the misconfiguration surfaces at the
    write rather than silently dropping the result into a shared namespace.
    """
    owner = user_id_from_scope(scope)
    if not owner:
        owner = (config_user_id or "").strip() or None
    if not owner:
        raise ValueError(_RESULT_WRITE_REQUIRES_OWNER_MSG)
    return owner
