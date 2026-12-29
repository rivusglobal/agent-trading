"""TargetSpec — immutable, hashable target/label descriptor."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Optional

_ALLOWED_BASE_TYPES = frozenset({"raw_return", "log_return", "vwap_return"})
_ALLOWED_TRANSFORMS = frozenset({"demean", "zscore", "residualize"})
_ALLOWED_WEIGHTINGS = frozenset({"equal", "sqrt_volume"})


@dataclass(frozen=True)
class ResidualizeConfig:
    """Configuration for residualization transform — market-agnostic."""

    factor_instruments: tuple
    factor_type: str = "equal_weighted"
    rolling_window: int = 168

    def __post_init__(self) -> None:
        if not isinstance(self.factor_instruments, tuple):
            raise TypeError(
                f"factor_instruments must be a tuple, got {type(self.factor_instruments).__name__}"
            )
        if len(self.factor_instruments) == 0:
            raise ValueError("factor_instruments must not be empty")
        if self.factor_type != "equal_weighted":
            raise ValueError(f"factor_type must be 'equal_weighted', got '{self.factor_type}'")
        if self.rolling_window < 2:
            raise ValueError(f"rolling_window must be >= 2, got {self.rolling_window}")


@dataclass(frozen=True)
class TargetSpec:
    """Immutable descriptor for a target/label specification."""

    name: str
    base_type: str
    horizon_bars: int
    transforms: tuple = ()
    weighting: str = "equal"
    validity_min_volume_usd: float = 0.0
    validity_min_instruments: int = 1
    validity_stale_bars: int = 4
    validity_max_return: float = 0.5
    outlier_clip: float = 3.0
    residualize_config: Optional[ResidualizeConfig] = None

    def __post_init__(self) -> None:
        if self.base_type not in _ALLOWED_BASE_TYPES:
            raise ValueError(
                f"base_type must be one of {sorted(_ALLOWED_BASE_TYPES)}, got '{self.base_type}'"
            )
        if not isinstance(self.transforms, tuple):
            raise TypeError(f"transforms must be a tuple, got {type(self.transforms).__name__}")
        for t in self.transforms:
            if t not in _ALLOWED_TRANSFORMS:
                raise ValueError(f"Unknown transform '{t}'. Allowed: {sorted(_ALLOWED_TRANSFORMS)}")
        if self.weighting not in _ALLOWED_WEIGHTINGS:
            raise ValueError(
                f"weighting must be one of {sorted(_ALLOWED_WEIGHTINGS)}, got '{self.weighting}'"
            )
        if self.horizon_bars < 1:
            raise ValueError(f"horizon_bars must be >= 1, got {self.horizon_bars}")
        if "residualize" in self.transforms and self.residualize_config is None:
            raise ValueError("residualize_config is required when 'residualize' is in transforms")

    @property
    def version_hash(self) -> str:
        """Deterministic 8-char hex hash of all spec fields."""
        payload = (
            self.name,
            self.base_type,
            self.horizon_bars,
            self.transforms,
            self.weighting,
            self.validity_min_volume_usd,
            self.validity_min_instruments,
            self.validity_stale_bars,
            self.validity_max_return,
            self.outlier_clip,
            self.residualize_config,
        )
        return hashlib.sha256(str(payload).encode()).hexdigest()[:8]


TARGET_RAW_4H = TargetSpec(
    name="raw_4h",
    base_type="raw_return",
    horizon_bars=4,
)

TARGET_RAW_24H = TargetSpec(
    name="raw_24h",
    base_type="raw_return",
    horizon_bars=24,
)

TARGET_RAW_72H = TargetSpec(
    name="raw_72h",
    base_type="raw_return",
    horizon_bars=72,
)

TARGET_RAW_168H = TargetSpec(
    name="raw_168h",
    base_type="raw_return",
    horizon_bars=168,
)

TARGET_DEMEAN_24H = TargetSpec(
    name="demean_24h",
    base_type="raw_return",
    horizon_bars=24,
    transforms=("demean",),
)

TARGET_ZSCORE_24H = TargetSpec(
    name="zscore_24h",
    base_type="raw_return",
    horizon_bars=24,
    transforms=("zscore",),
)

TARGET_RESIDUAL_24H = TargetSpec(
    name="residual_24h",
    base_type="raw_return",
    horizon_bars=24,
    transforms=("residualize",),
    residualize_config=ResidualizeConfig(
        factor_instruments=("INSTRUMENT_A", "INSTRUMENT_B"),
    ),
)

TARGET_VWAP_24H = TargetSpec(
    name="vwap_24h",
    base_type="vwap_return",
    horizon_bars=24,
)

TARGET_RESIDUAL_ZSCORE_24H = TargetSpec(
    name="residual_zscore_24h",
    base_type="raw_return",
    horizon_bars=24,
    transforms=("residualize", "zscore"),
    residualize_config=ResidualizeConfig(
        factor_instruments=("okx_perp:BTC-USDT-SWAP",),
        rolling_window=168,
    ),
)


_TARGET_SPEC_REGISTRY = {
    TARGET_RAW_4H.version_hash: TARGET_RAW_4H,
    TARGET_RAW_24H.version_hash: TARGET_RAW_24H,
    TARGET_RAW_72H.version_hash: TARGET_RAW_72H,
    TARGET_RAW_168H.version_hash: TARGET_RAW_168H,
    TARGET_DEMEAN_24H.version_hash: TARGET_DEMEAN_24H,
    TARGET_ZSCORE_24H.version_hash: TARGET_ZSCORE_24H,
    TARGET_RESIDUAL_24H.version_hash: TARGET_RESIDUAL_24H,
    TARGET_VWAP_24H.version_hash: TARGET_VWAP_24H,
    TARGET_RESIDUAL_ZSCORE_24H.version_hash: TARGET_RESIDUAL_ZSCORE_24H,
}


def build_target_spec_from_config(cfg: dict) -> TargetSpec:
    """Construct a TargetSpec from a JSON-compatible config dict."""
    residualize_raw = cfg.get("residualize_config")
    res_config: Optional[ResidualizeConfig] = None
    if residualize_raw is not None:
        fi = residualize_raw.get("factor_instruments", ())
        if isinstance(fi, list):
            fi = tuple(fi)
        res_config = ResidualizeConfig(
            factor_instruments=fi,
            factor_type=residualize_raw.get("factor_type", "equal_weighted"),
            rolling_window=residualize_raw.get("rolling_window", 168),
        )

    transforms = cfg.get("transforms", ())
    if isinstance(transforms, list):
        transforms = tuple(transforms)

    return TargetSpec(
        name=cfg["name"],
        base_type=cfg["base_type"],
        horizon_bars=cfg["horizon_bars"],
        transforms=transforms,
        weighting=cfg.get("weighting", "equal"),
        validity_min_volume_usd=cfg.get("validity_min_volume_usd", 0.0),
        validity_min_instruments=cfg.get("validity_min_instruments", 1),
        validity_stale_bars=cfg.get("validity_stale_bars", 4),
        validity_max_return=cfg.get("validity_max_return", 0.5),
        outlier_clip=cfg.get("outlier_clip", 3.0),
        residualize_config=res_config,
    )
