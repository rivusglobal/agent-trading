"""The ``positions_wallets`` strategy param and what it implies for the engine's universe.

Import-light on purpose: the launch gates, ``RivusConfig.validate`` and the runner all read it, and
none of them may pull in the producers (readers, HTTP clients) to do so.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from rivus.core.contracts.execution_mode import ExecutionMode
from rivus.core.market_data.fields.ingestion.constant import (
    WALLET_POSITIONS_MAX_DECLARED_WALLETS,
    WALLET_POSITIONS_PARAM,
)
from rivus.core.market_data.fields.ingestion.wallet.flow_identity import is_wallet_address


def declared_positions_wallets(strategy_params: Mapping[str, object]) -> tuple[str, ...]:
    """The wallets named in ``positions_wallets``; ``()`` when the param is absent.

    Every entry must be a canonical lowercase address and appear once (an address is never
    normalized); anything else raises.
    """
    if WALLET_POSITIONS_PARAM not in strategy_params:
        return ()
    declared = strategy_params[WALLET_POSITIONS_PARAM]
    if type(declared) is not list:  # boundary: untrusted JSON; ValueError is the launch contract
        raise ValueError(f"strategy param {WALLET_POSITIONS_PARAM!r} must be a list of addresses")
    n_bad = sum(1 for w in declared if not isinstance(w, str) or not is_wallet_address(w))
    n_repeated = len(declared) - len(set(map(str, declared)))
    if len(declared) > WALLET_POSITIONS_MAX_DECLARED_WALLETS:
        raise ValueError(
            f"strategy param {WALLET_POSITIONS_PARAM!r} declares {len(declared)} wallets; "
            f"at most {WALLET_POSITIONS_MAX_DECLARED_WALLETS} are allowed"
        )
    if n_bad or n_repeated:
        raise ValueError(
            f"strategy param {WALLET_POSITIONS_PARAM!r} must hold distinct canonical lowercase "
            f"0x + 40-hex addresses; {n_bad} invalid, {n_repeated} repeated"
        )
    return tuple(declared)


def follows_positions_universe(
    mode: str | None, instruments: Sequence[str], strategy_params: Mapping[str, object]
) -> bool:
    """Whether the engine's whole universe is the declared wallets' positions.

    True only for a PAPER run that declares at least one wallet and lists no instrument: the
    markets are registered at runtime on first sight of a snapshot, so there is nothing to
    configure up front. A run with neither a declared wallet nor an instrument is not covered
    and stays an empty-universe error.
    """
    return (
        mode == ExecutionMode.PAPER
        and not instruments
        and bool(declared_positions_wallets(strategy_params))
    )
