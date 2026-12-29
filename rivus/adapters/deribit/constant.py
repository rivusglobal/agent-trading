"""Constants of ``rivus.adapters.deribit``."""

from __future__ import annotations

from datetime import date

from rivus.core.market_data.fields.constant import IV_25C_30D, IV_25P_30D

# Deribit's public get_book_summary_by_currency options endpoint serves the
# 25-delta/30-day IV interpolation that feeds the SAME iv_25p_30d/iv_25c_30d
# field names ORATS owns (equity-only). A distinct availability client from
# CLIENT_ORATS names the real serving vendor for the crypto rows.
CLIENT_DERIBIT_OPTIONS = "deribit_options"

# Deribit options-IV field provenance. Deribit writes into the SAME
# iv_25p_30d/iv_25c_30d field names ORATS owns -- same convention as
# ORATS_FETCH_FIELD_ID (a dict, since it maps two field names to Deribit
# provenance strings), used as ``fetch_field_id`` metadata on the availability
# rows. Documentation-string convention, not a programmatic lookup key.
DERIBIT_OPTIONS_FETCH_FIELD_ID: dict[str, str] = {
    IV_25P_30D: "get_book_summary_by_currency.mark_iv[interpolated 25d-put/30d]",
    IV_25C_30D: "get_book_summary_by_currency.mark_iv[interpolated 25d-call/30d]",
}

# Deribit's public get_volatility_index_data endpoint serves the 30-day DVOL
# volatility index for BTC and ETH starting 2021-03-24T00:00:00Z (zero API key).
# Exposed under its own dedicated field name, kept strictly distinct from ORATS
# ``iv_atm_30d`` so the two methodologies are never spliced.
CLIENT_DERIBIT_DVOL = "deribit_dvol"
DERIBIT_DVOL_CLI_NAME = "deribit-dvol"
DERIBIT_DVOL_30D = "deribit_dvol_30d"
DERIBIT_DVOL_RESOLUTION_SECONDS = 3600
DERIBIT_DVOL_HISTORY_FLOOR = date(2021, 3, 24)
DERIBIT_DVOL_SUPPORTED_CURRENCIES: frozenset[str] = frozenset({"BTC", "ETH"})
DERIBIT_DVOL_FETCH_FIELD_ID = "get_volatility_index_data.close[resolution=3600]"
