"""Where one ``publish_basket`` run writes."""

from __future__ import annotations

from dataclasses import dataclass

from rivus.core.infra.storage.base import StorageBackend
from rivus.core.market_data.baskets.client import BasketClient


@dataclass(frozen=True)
class BasketPublishTargets:
    """The hot-copy ``client`` and the cold-store ``backend``."""

    client: BasketClient
    backend: StorageBackend
