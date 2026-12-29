"""ORATS ingestion constants."""

from __future__ import annotations

from rivus.core.market_data.fields.constant import IV_25C_30D, IV_25P_30D

CLIENT_ORATS = "orats"

ORATS_TOKEN_ENV = "ORATS_TOKEN"

IV_ATM_30D = "iv_atm_30d"

IV_ATM_60D = "iv_atm_60d"

IV_BUTTERFLY_30D = "iv_butterfly_30d"

ORATS_IV_FIELD_NAMES: tuple[str, ...] = (
    IV_25P_30D,
    IV_25C_30D,
    IV_ATM_30D,
    IV_ATM_60D,
    IV_BUTTERFLY_30D,
)

# ORATS payload keys (the vendor's own field codes) for each field name. Also
# used as ``fetch_field_id`` on the availability rows.
ORATS_FETCH_FIELD_ID: dict[str, str] = {
    IV_25P_30D: "iv25delta30dPut",
    IV_25C_30D: "iv25delta30dCall",
    IV_ATM_30D: "atmiv30d",
    IV_ATM_60D: "atmiv60d",
    IV_BUTTERFLY_30D: "fly25delta30d",
}
