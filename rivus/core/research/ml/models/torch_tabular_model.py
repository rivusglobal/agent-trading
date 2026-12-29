"""Shared PyTorch core of the tabular PredictionModel wrappers (MLP, transformer, TRA)."""

from __future__ import annotations

import io
import json
import logging
from abc import ABC, abstractmethod
from dataclasses import Field, asdict, fields, replace
from typing import TYPE_CHECKING, Any, ClassVar, Generic, Optional, Protocol, TypeVar

import numpy as np

from rivus.core.research.ml.diagnostics import subsample_loss_curve
from rivus.core.research.ml.models.protocol import ModelArtifacts

if TYPE_CHECKING:
    import torch
    import torch.nn as nn

logger = logging.getLogger(__name__)


class TabularConfig(Protocol):
    """The training knobs every torch tabular config dataclass carries."""

    __dataclass_fields__: ClassVar[dict[str, Field[object]]]

    @property
    def input_dim(self) -> int: ...

    @property
    def learning_rate(self) -> float: ...

    @property
    def epochs(self) -> int: ...

    @property
    def batch_size(self) -> int: ...

    @property
    def early_stop_patience(self) -> int: ...


ConfigT = TypeVar("ConfigT", bound=TabularConfig)


def get_device() -> str:
    """Detect best available device: MPS (Apple Silicon), CUDA, or CPU."""
    import torch

    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def serialize_model(model_type: str, network: nn.Module, config: TabularConfig) -> ModelArtifacts:
    """Serialize ``network``'s state_dict and ``config`` to in-memory blobs."""
    import torch

    buffer = io.BytesIO()
    torch.save(network.state_dict(), buffer)
    config_dict = {"model_type": model_type, **asdict(config)}
    return ModelArtifacts(
        weights=buffer.getvalue(),
        config=json.dumps(config_dict, indent=2).encode("utf-8"),
    )


def load_weights(network: nn.Module, weights: bytes, device: str) -> None:
    """Load a ``serialize_model`` weights blob into ``network`` and move it to ``device``."""
    import torch

    network.load_state_dict(torch.load(io.BytesIO(weights), map_location=device, weights_only=True))
    network.to(device)


class TorchTabularModel(ABC, Generic[ConfigT]):
    """Single-output regression wrapper over a ``nn.Module`` from features to a scalar."""

    _config_cls: ClassVar[type[Any]]
    _no_importance_reason: ClassVar[str]

    def __init__(self, config: Optional[ConfigT] = None) -> None:
        self._config: ConfigT = config or self._config_cls()
        self._network: Optional[nn.Module] = None
        self._device = get_device()

    @abstractmethod
    def _build_network(self) -> nn.Module:
        """Build a freshly initialised network from ``self._config``."""

    @property
    @abstractmethod
    def model_type(self) -> str:
        """Return model type string: 'mlp', 'transformer'."""

    def _run_epoch(
        self,
        optimizer: torch.optim.Optimizer,
        loss_fn: nn.Module,
        data: tuple[torch.Tensor, torch.Tensor],
        batch_size: int,
    ) -> float:
        """One shuffled pass over the training data; returns the mean batch loss."""
        import torch

        assert self._network is not None
        x_t, y_t = data
        n_samples = len(x_t)
        self._network.train()
        indices = torch.randperm(n_samples, device=self._device)
        epoch_loss = 0.0
        n_batches = 0

        for start in range(0, n_samples, batch_size):
            batch_idx = indices[start : start + batch_size]
            x_batch = x_t[batch_idx]
            y_batch = y_t[batch_idx]

            optimizer.zero_grad()
            preds = self._network(x_batch)
            loss = loss_fn(preds, y_batch)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1
        return epoch_loss / max(n_batches, 1)

    def _validation_loss(
        self, loss_fn: nn.Module, x_val_t: torch.Tensor, y_val_t: torch.Tensor
    ) -> float:
        import torch

        assert self._network is not None
        self._network.eval()
        with torch.no_grad():
            val_preds = self._network(x_val_t)
            return loss_fn(val_preds, y_val_t).item()

    def fit(
        self,
        x: np.ndarray,
        y: np.ndarray,
        sample_weight: Optional[np.ndarray] = None,
        eval_set: Optional[list[tuple[np.ndarray, np.ndarray]]] = None,
    ) -> dict:
        """Train the network. Returns metrics dict."""
        import torch
        import torch.nn as nn

        input_dim = x.shape[1]
        if self._config.input_dim != input_dim:
            self._config = replace(self._config, input_dim=input_dim)

        self._network = self._build_network()
        self._network.to(self._device)

        optimizer = torch.optim.Adam(self._network.parameters(), lr=self._config.learning_rate)
        loss_fn = nn.MSELoss()

        x_t = torch.tensor(x, dtype=torch.float32, device=self._device)
        y_t = torch.tensor(y, dtype=torch.float32, device=self._device)

        # Validation data for early stopping
        x_val_t = None
        y_val_t = None
        if eval_set:
            x_val, y_val = eval_set[0]
            x_val_t = torch.tensor(x_val, dtype=torch.float32, device=self._device)
            y_val_t = torch.tensor(y_val, dtype=torch.float32, device=self._device)

        best_val_loss = float("inf")
        patience_counter = 0
        best_state = None
        train_losses: list[float] = []
        val_losses: list[float] = []

        batch_size = min(self._config.batch_size, len(x_t))

        for epoch in range(self._config.epochs):
            train_losses.append(self._run_epoch(optimizer, loss_fn, (x_t, y_t), batch_size))

            if x_val_t is not None and y_val_t is not None:
                val_loss = self._validation_loss(loss_fn, x_val_t, y_val_t)
                val_losses.append(val_loss)

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                    best_state = {k: v.clone() for k, v in self._network.state_dict().items()}
                else:
                    patience_counter += 1
                    if patience_counter >= self._config.early_stop_patience:
                        logger.info(
                            "Early stopping at epoch %d (patience=%d)",
                            epoch,
                            self._config.early_stop_patience,
                        )
                        break

        # Restore best weights if early stopping was used
        if best_state is not None:
            self._network.load_state_dict(best_state)

        metrics: dict = {
            "best_iteration": len(train_losses),
            "final_train_loss": train_losses[-1] if train_losses else 0.0,
            "epochs_trained": len(train_losses),
            "device": self._device,
            "loss_curve": subsample_loss_curve(train_losses, val_losses if val_losses else None),
        }
        if x_val_t is not None:
            metrics["best_val_loss"] = best_val_loss

        return metrics

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Return predictions."""
        import torch

        if self._network is None:
            raise RuntimeError(f"{type(self).__name__}.fit() must be called before predict()")
        self._network.eval()
        x_t = torch.tensor(x, dtype=torch.float32, device=self._device)
        with torch.no_grad():
            preds = self._network(x_t)
        return preds.cpu().numpy()

    def feature_importance(self, importance_type: str = "gain") -> np.ndarray:
        """No native feature-importance measure.

        Raises:
            NotImplementedError: always — the backend is not an end-to-end-tested backend (see
                ``E2E_TESTED_MODEL_BACKENDS``); this stub exists for protocol completeness only.
        """
        raise NotImplementedError(
            f"{type(self).__name__}.feature_importance is not implemented: "
            f"{self._no_importance_reason}"
        )

    def to_artifacts(self) -> ModelArtifacts:
        """Serialize state_dict and config to in-memory blobs."""
        if self._network is None:
            raise RuntimeError(f"{type(self).__name__}.fit() must be called before to_artifacts()")
        return serialize_model(self.model_type, self._network, self._config)

    @classmethod
    def _config_from_dict(cls, config_dict: dict) -> ConfigT:
        return cls._config_cls(**{f.name: config_dict[f.name] for f in fields(cls._config_cls)})

    @classmethod
    def from_artifacts(cls, weights: bytes, config: bytes) -> TorchTabularModel[ConfigT]:
        """Rebuild a model from ``to_artifacts`` bytes."""
        obj = cls(cls._config_from_dict(json.loads(config)))
        obj._network = obj._build_network()
        obj._device = get_device()
        load_weights(obj._network, weights, obj._device)
        return obj
