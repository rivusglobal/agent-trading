"""Pure construction of a wallet-positions snapshot from Data API holdings."""

from __future__ import annotations

from datetime import datetime
from decimal import Context, Decimal, Inexact, InvalidOperation, Overflow, localcontext
from typing import Mapping

from rivus.core.market_data.fields.ingestion.wallet.position_snapshot_row import (
    WalletPositionSnapshotRow,
)
from rivus.core.market_data.fields.ingestion.wallet.types import WalletPositionsSnapshot
from rivus.core.prediction_markets.contracts.prediction_contract import ContractSide
from rivus.core.prediction_markets.contracts.prediction_contract_spec import PredictionContractSpec
from rivus.core.prediction_markets.data.wallet_holding import WalletHolding
from rivus.core.prediction_markets.data.wallet_holdings import WalletHoldings
from rivus.core.trading.engine.token_price import TokenPrice

# Sums over a wallet's legs run in this context: an inexact or overflowing result raises instead
# of rounding silently (the row bounds make the sums exact; this is the guard that proves it).
_EXACT = Context(prec=28, traps=[Inexact, InvalidOperation, Overflow])


def _side(holding: WalletHolding, spec: PredictionContractSpec) -> ContractSide:
    if holding.asset == spec.yes_token_id:
        return ContractSide.YES
    if holding.asset == spec.no_token_id:
        return ContractSide.NO
    raise ValueError(
        f"Prediction-venue position in {spec.instrument_id} holds token {holding.asset}, which is "
        "neither its YES nor its NO token"
    )


def build_wallet_positions_snapshot(
    wallet: str,
    taken_at: datetime,
    read: WalletHoldings,
    specs: Mapping[str, PredictionContractSpec],
    n_pending: int,
) -> WalletPositionsSnapshot:
    """One row per held market whose condition id is in ``specs`` (lowercase keys).
    ``n_pending`` is the number of held markets the caller did not resolve this read.

    A held market with no spec is counted in ``n_unmapped``; the read's dropped rows are
    carried as counts. A repeated (condition, token) pair raises (never summed). A wallet whose
    held markets are ALL unmapped (or that holds nothing, or only zero-size rows) is a valid
    EMPTY snapshot carrying the counts, so a consumer can still see the wallet flat (a consumer
    treats ``n_unmapped`` as the reason, never as exit). Only a read in which every row was
    invalid and none was held raises (fail only at zero usable; an API shape change).
    """
    by_condition: dict[str, list[WalletHolding]] = {}
    seen: set[tuple[str, str]] = set()
    for holding in read.holdings:
        pair = (holding.condition_id, holding.asset)
        if pair in seen:
            raise ValueError(f"wallet {wallet} repeats token {pair[1]} of market {pair[0]}")
        seen.add(pair)
        by_condition.setdefault(holding.condition_id, []).append(holding)
    rows: list[WalletPositionSnapshotRow] = []
    for condition, held in by_condition.items():
        if condition not in specs:
            continue
        spec = specs[condition]
        legs = [(_side(h, spec), h) for h in held]
        with localcontext(_EXACT):
            net = sum((h.size if s is ContractSide.YES else -h.size for s, h in legs), Decimal("0"))
        # Tie on size: the YES leg's price is taken (documented, deterministic).
        side, dominant = max(legs, key=lambda leg: (leg[1].size, leg[0] is ContractSide.YES))
        rows.append(
            WalletPositionSnapshotRow(
                instrument_id=spec.instrument_id,
                net_yes_shares=net,
                last_event_ts=max(h.last_event_at for h in held),
                avg_entry_price=TokenPrice(side, dominant.avg_price).yes_terms(),
                redeemable=any(h.redeemable for h in held),
            )
        )
    if read.n_invalid_rows and not by_condition:
        raise ValueError(
            f"wallet {wallet} has {read.n_invalid_rows} invalid rows and no usable row"
        )
    return WalletPositionsSnapshot(
        wallet=wallet,
        taken_at=taken_at,
        rows=tuple(sorted(rows, key=lambda r: r.instrument_id)),
        n_unmapped=len(by_condition) - len(rows),
        n_invalid_rows=read.n_invalid_rows,
        n_zero_size_rows=read.n_zero_size_rows,
        n_pending=n_pending,
    )
