"""What a standing-order-13 skip stage drops from: the config, the bar and spec maps, the counts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Generic, MutableMapping, TypeVar

if TYPE_CHECKING:
    from rivus.core.infra.config.rivus_config import RivusConfig

_BarsT = TypeVar("_BarsT")
_SpecT = TypeVar("_SpecT")


@dataclass(frozen=True)
class SkipContext(Generic[_BarsT, _SpecT]):
    """Inputs shared by the density and unusable-bar skip stages.

    A dropped instrument is removed from ``bars``, ``contract_specs`` and the config lists in place.
    """

    config: "RivusConfig"
    reference_ids: set[str]
    requested: int
    bars: MutableMapping[str, _BarsT]
    contract_specs: MutableMapping[str, _SpecT]
