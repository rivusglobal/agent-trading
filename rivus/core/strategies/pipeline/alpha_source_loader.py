"""AlphaSourceLoader — the only place pool alpha source is imported.

An inline blend runs each pool alpha's own family in the engine/strategy child. The trusted
parent resolved and pinned the source (code hash verified against the admitted pool row) and
staged it under ``RIVUS_ALPHA_SOURCE_ROOT``; this loader re-hashes the staged bytes, imports
exactly those bytes through importlib, and instantiates the zero-argument class. A hash mismatch
raises; there is no fallback to another source. In-process execution of pool alpha code is an
accepted risk; its security review is tracked elsewhere.
"""

from __future__ import annotations

import hashlib
import importlib.util
import sys
from dataclasses import dataclass
from datetime import datetime

from rivus.core.market_data.local_file_io import require_local_file_io
from rivus.core.strategies.pipeline.alpha.errors import (
    AlphaInlineComputeError,
    AlphaSourceHashMismatchError,
    AlphaSourceNotStagedError,
)
from rivus.core.strategies.pipeline.alpha.types import AlphaSourcePins
from rivus.core.strategies.pipeline.declaring.lookback_declaring import LookbackDeclaring
from rivus.core.strategies.pipeline.family_protocol import AlphaFamilyLike
from rivus.core.strategies.pipeline.verified_source_loader import VerifiedSourceLoader


@dataclass(frozen=True)
class AlphaSourceLoader:
    """Loads a pinned alpha family; ``pins`` is read once from the staged root."""

    pins: AlphaSourcePins

    def code_hash(self, alpha_id: str) -> str:
        return self.pins.pin(alpha_id).code_hash

    def load(self, alpha_id: str, at: datetime) -> AlphaFamilyLike:
        """Verify, import and instantiate the pinned family of ``alpha_id`` at decision ``at``.

        Raises:
            AlphaInlineComputeError: the alpha's own code raised (including ``SystemExit``) on
                import, construction or ``required_lookback_bars()`` (its module is removed
                from ``sys.modules``); the cause is chained. Other ``BaseException``
                (``KeyboardInterrupt``) also removes the module but propagates unwrapped.
            AlphaSourceNotStagedError: no pin, or the staged file is outside the root.
            AlphaSourceHashMismatchError: the staged bytes are not the pinned bytes.
            ValueError: the instantiated family declares no lookback, or a deeper one than
                the parent pinned (the strategy's warm-up would starve it); its module is
                removed from ``sys.modules`` too.
        """
        pin = self.pins.pin(alpha_id)
        path = (self.pins.root / pin.file).resolve()
        if not path.is_relative_to(self.pins.root):
            raise AlphaSourceNotStagedError(f"alpha {alpha_id} source {pin.file} is outside root")
        file_port = require_local_file_io()
        body = file_port.read_bytes(path)
        actual = hashlib.sha256(body).hexdigest()
        if actual != pin.code_hash:
            raise AlphaSourceHashMismatchError(
                alpha_id=alpha_id, expected=pin.code_hash, actual=actual
            )
        module_name = f"_pool_alpha_{pin.code_hash[:16]}"
        spec = importlib.util.spec_from_loader(module_name, VerifiedSourceLoader(str(path), body))
        if spec is None or spec.loader is None:
            raise AlphaSourceNotStagedError(f"alpha {alpha_id} source cannot be imported")
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        # Boundary: importing, constructing and asking the pool alpha for its lookback run its
        # own code.
        try:
            spec.loader.exec_module(module)
            family = getattr(module, pin.class_name)()
            declared = (
                family.required_lookback_bars() if isinstance(family, LookbackDeclaring) else None
            )
        except (Exception, SystemExit) as exc:
            sys.modules.pop(module_name, None)
            raise AlphaInlineComputeError(
                alpha_id=alpha_id, code_hash=pin.code_hash, timestamp=at, cause=exc
            ) from exc
        except BaseException:
            # KeyboardInterrupt and the like propagate untouched; the failed module must not stay.
            sys.modules.pop(module_name, None)
            raise
        if not isinstance(family, AlphaFamilyLike) or declared is None:
            sys.modules.pop(module_name, None)
            raise ValueError(
                f"alpha {alpha_id} must implement compute() and required_lookback_bars(); "
                "an inline alpha declares the history it needs"
            )
        if type(declared) is not int or declared < 0:
            sys.modules.pop(module_name, None)
            raise ValueError(
                f"alpha {alpha_id} declares lookback {declared!r}; it must be a non-negative int"
            )
        if declared > pin.lookback_bars:
            sys.modules.pop(module_name, None)
            raise ValueError(
                f"alpha {alpha_id} declares lookback {declared} but the parent pinned "
                f"{pin.lookback_bars}; the strategy's warm-up would starve it"
            )
        return family
