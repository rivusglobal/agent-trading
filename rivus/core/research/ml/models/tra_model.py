"""``TRAModel``: Temporal Routing Adaptor as a ``PredictionModel``.

Original implementation of the TRA idea (cf. Microsoft qlib, MIT; no qlib code or
dependency). A learned router weights K head predictors; ``fit`` gets only flat ``(X, y)``,
so regimes are inferred from ``X``.

Loss = MSE - router_entropy_weight * mean entropy of routing weights. Entropy is minimized so
routing stays peaked; without it the router can collapse to a uniform average.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Optional

import numpy as np

from rivus.core.research.ml.diagnostics import subsample_loss_curve
from rivus.core.research.ml.models.protocol import ModelArtifacts
from rivus.core.research.ml.models.torch_tabular_model import (
    get_device,
    load_weights,
    serialize_model,
)

if TYPE_CHECKING:
    import torch
    import torch.nn as nn

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TRAConfig:
    """Configuration for the TRA model."""

    input_dim: int = 0
    n_heads: int = 3
    hidden_dim: int = 64
    router_hidden_dim: int = 32
    dropout: float = 0.5
    activation: str = "relu"
    learning_rate: float = 1e-3
    epochs: int = 100
    batch_size: int = 512
    early_stop_patience: int = 10
    router_entropy_weight: float = 0.01


class _TRANetwork:
    """K independent head MLPs + one router MLP producing routing weights."""

    def __new__(cls, config: TRAConfig) -> nn.Module:
        import torch
        import torch.nn as nn

        class _Network(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                activation_cls = nn.ReLU if config.activation == "relu" else nn.Tanh

                self.heads = nn.ModuleList(
                    [
                        nn.Sequential(
                            nn.Linear(config.input_dim, config.hidden_dim),
                            activation_cls(),
                            nn.Dropout(config.dropout),
                            nn.Linear(config.hidden_dim, 1),
                        )
                        for _ in range(config.n_heads)
                    ]
                )
                self.router = nn.Sequential(
                    nn.Linear(config.input_dim, config.router_hidden_dim),
                    activation_cls(),
                    nn.Linear(config.router_hidden_dim, config.n_heads),
                )

            def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                """Return (prediction, routing_weights)."""
                head_outputs = torch.cat([h(x) for h in self.heads], dim=-1)  # (batch, K)
                routing_weights = torch.softmax(self.router(x), dim=-1)  # (batch, K)
                prediction = (head_outputs * routing_weights).sum(dim=-1)  # (batch,)
                return prediction, routing_weights

        return _Network()


def _mean_batch_entropy(routing_weights: "torch.Tensor") -> "torch.Tensor":
    """Mean per-sample entropy of the routing-weight distribution over a batch.

    Entropy is computed in nats: ``-sum(p * log(p))`` per sample, then
    averaged across the batch. A small epsilon avoids ``log(0)`` for routing
    weights that saturate to exactly zero.
    """
    import torch

    eps = 1e-12
    per_sample_entropy = -(routing_weights * torch.log(routing_weights + eps)).sum(dim=-1)
    return per_sample_entropy.mean()


class TRAModel:
    """PyTorch Temporal Routing Adaptor wrapper satisfying the PredictionModel protocol."""

    def __init__(self, config: Optional[TRAConfig] = None) -> None:
        self._config = config or TRAConfig()
        self._network: Optional[nn.Module] = None
        self._device = get_device()

    def _run_epoch(
        self,
        optimizer: torch.optim.Optimizer,
        mse_fn: nn.Module,
        data: tuple[torch.Tensor, torch.Tensor],
        batch_size: int,
    ) -> tuple[float, float]:
        """One shuffled pass; returns the mean batch MSE and mean routing entropy."""
        import torch

        assert self._network is not None
        x_t, y_t = data
        n_samples = len(x_t)
        self._network.train()
        indices = torch.randperm(n_samples, device=self._device)
        epoch_loss = 0.0
        epoch_entropy = 0.0
        n_batches = 0

        for start in range(0, n_samples, batch_size):
            batch_idx = indices[start : start + batch_size]
            x_batch = x_t[batch_idx]
            y_batch = y_t[batch_idx]

            optimizer.zero_grad()
            preds, routing_weights = self._network(x_batch)
            entropy = _mean_batch_entropy(routing_weights)
            loss = mse_fn(preds, y_batch) - self._config.router_entropy_weight * entropy
            loss.backward()
            optimizer.step()

            epoch_loss += mse_fn(preds, y_batch).item()
            epoch_entropy += entropy.item()
            n_batches += 1
        return epoch_loss / max(n_batches, 1), epoch_entropy / max(n_batches, 1)

    def _validation_loss(
        self, mse_fn: nn.Module, x_val_t: torch.Tensor, y_val_t: torch.Tensor
    ) -> float:
        import torch

        assert self._network is not None
        self._network.eval()
        with torch.no_grad():
            val_preds, _ = self._network(x_val_t)
            return mse_fn(val_preds, y_val_t).item()

    def fit(
        self,
        x: np.ndarray,
        y: np.ndarray,
        sample_weight: Optional[np.ndarray] = None,
        eval_set: Optional[list[tuple[np.ndarray, np.ndarray]]] = None,
    ) -> dict:
        """Train TRA model. Returns metrics dict."""
        import torch
        import torch.nn as nn

        input_dim = x.shape[1]
        if self._config.input_dim != input_dim:
            self._config = replace(self._config, input_dim=input_dim)

        self._network = _TRANetwork(self._config)
        self._network.to(self._device)

        optimizer = torch.optim.Adam(self._network.parameters(), lr=self._config.learning_rate)
        mse_fn = nn.MSELoss()

        x_t = torch.tensor(x, dtype=torch.float32, device=self._device)
        y_t = torch.tensor(y, dtype=torch.float32, device=self._device)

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
        last_train_entropy = float("nan")

        batch_size = min(self._config.batch_size, len(x_t))

        for epoch in range(self._config.epochs):
            epoch_loss, last_train_entropy = self._run_epoch(
                optimizer, mse_fn, (x_t, y_t), batch_size
            )
            train_losses.append(epoch_loss)

            if x_val_t is not None and y_val_t is not None:
                val_loss = self._validation_loss(mse_fn, x_val_t, y_val_t)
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

        if best_state is not None:
            self._network.load_state_dict(best_state)

        metrics: dict = {
            "best_iteration": len(train_losses),
            "final_train_loss": train_losses[-1] if train_losses else 0.0,
            "epochs_trained": len(train_losses),
            "device": self._device,
            "mean_routing_entropy": last_train_entropy,
            "loss_curve": subsample_loss_curve(train_losses, val_losses if val_losses else None),
        }
        if x_val_t is not None:
            metrics["best_val_loss"] = best_val_loss

        return metrics

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Return predictions (routing-weighted combination of head outputs)."""
        import torch

        if self._network is None:
            raise RuntimeError("TRAModel.fit() must be called before predict()")
        self._network.eval()
        x_t = torch.tensor(x, dtype=torch.float32, device=self._device)
        with torch.no_grad():
            preds, _ = self._network(x_t)
        return preds.cpu().numpy()

    def predict_with_routing_weights(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (predictions, routing_weights) — test/diagnostics-only accessor.

        Not part of the ``PredictionModel`` protocol; exposes the router's
        per-sample head weights so capability tests can verify genuine
        routing occurred (routing weights differing materially across
        planted regime blocks) rather than the router degenerating to a
        uniform blend.
        """
        import torch

        if self._network is None:
            raise RuntimeError(
                "TRAModel.fit() must be called before predict_with_routing_weights()"
            )
        self._network.eval()
        x_t = torch.tensor(x, dtype=torch.float32, device=self._device)
        with torch.no_grad():
            preds, routing_weights = self._network(x_t)
        return preds.cpu().numpy(), routing_weights.cpu().numpy()

    def feature_importance(self, importance_type: str = "gain") -> np.ndarray:
        """Raises:
        NotImplementedError: always. K independent heads plus a router have no native
            importance.
        """
        raise NotImplementedError(
            "TRAModel.feature_importance is not implemented: routing architectures have no "
            "native per-feature importance measure (K heads + a router each have distinct "
            "gradients with no clean single-model interpretation)."
        )

    def to_artifacts(self) -> ModelArtifacts:
        """Serialize state_dict and config to in-memory blobs."""
        if self._network is None:
            raise RuntimeError("TRAModel.fit() must be called before to_artifacts()")
        return serialize_model(self.model_type, self._network, self._config)

    @classmethod
    def from_artifacts(cls, weights: bytes, config: bytes) -> "TRAModel":
        """Rebuild a model from ``to_artifacts`` bytes."""
        config_dict = json.loads(config)
        model_config = TRAConfig(
            input_dim=config_dict["input_dim"],
            n_heads=config_dict["n_heads"],
            hidden_dim=config_dict["hidden_dim"],
            router_hidden_dim=config_dict["router_hidden_dim"],
            dropout=config_dict["dropout"],
            activation=config_dict["activation"],
            learning_rate=config_dict["learning_rate"],
            epochs=config_dict["epochs"],
            batch_size=config_dict["batch_size"],
            early_stop_patience=config_dict["early_stop_patience"],
            router_entropy_weight=config_dict["router_entropy_weight"],
        )
        obj = cls(model_config)
        obj._network = _TRANetwork(model_config)
        obj._device = get_device()
        load_weights(obj._network, weights, obj._device)
        return obj

    @property
    def model_type(self) -> str:
        return "tra"
