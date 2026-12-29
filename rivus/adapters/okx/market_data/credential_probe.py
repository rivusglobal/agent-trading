"""The authenticated OKX positions call that tells a user's stored credentials apart."""

from __future__ import annotations

import requests

from rivus.adapters.okx.constant import okx_endpoints_for_region
from rivus.adapters.okx.market_data.exchange import (
    OKX_DEFAULT_RATE_LIMIT,
    OKXApiError,
    OKXAuthenticationError,
    OKXExchangeAdapter,
)
from rivus.adapters.okx.types import OkxConnection
from rivus.core.infra.hooks.exchange_credential_probe_hook import (
    ExchangeProbeResult,
    ExchangeProbeVerdict,
)
from rivus.core.market_data.errors.code import stored_class_name
from rivus.core.trading.brokers.types import BrokerAccountRegion


def probe_okx_credentials(
    api_key: str,
    api_secret: str,
    passphrase: str,
    region: BrokerAccountRegion = BrokerAccountRegion.GLOBAL,
) -> ExchangeProbeResult:
    """ACCEPTED or REJECTED when OKX answered; NO_VERDICT when the call never got an answer.

    Targets strictly the REST endpoint for ``region`` and never falls back to another region.
    OKX answers HTTP 200 for everything, so busy/5xx errors and transport failures say nothing about
    the credential.
    """
    endpoints = okx_endpoints_for_region(region)
    adapter = OKXExchangeAdapter(
        api_key=api_key,
        api_secret=api_secret,
        passphrase=passphrase,
        connection=OkxConnection(endpoints.rest_base_url, OKX_DEFAULT_RATE_LIMIT),
        http_client=None,
    )
    try:
        adapter.get_positions()
    except OKXAuthenticationError as exc:
        return ExchangeProbeResult(ExchangeProbeVerdict.REJECTED, str(exc), stored_class_name(exc))
    except (requests.exceptions.RequestException, OKXApiError) as exc:
        return ExchangeProbeResult(
            ExchangeProbeVerdict.NO_VERDICT, str(exc), stored_class_name(exc)
        )
    return ExchangeProbeResult(ExchangeProbeVerdict.ACCEPTED, "", "")
