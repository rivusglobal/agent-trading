"""MLPModel — PyTorch MLP wrapper implementing PredictionModel protocol."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from rivus.core.research.ml.models.torch_tabular_model import TorchTabularModel

if TYPE_CHECKING:
    import torch
    import torch.nn as nn


@dataclass(frozen=True)
class MLPConfig:
    """Configuration for the MLP model."""

    input_dim: int = 0
    hidden_dims: tuple = (256, 128)
    dropout: float = 0.5
    activation: str = "relu"
    learning_rate: float = 1e-3
    epochs: int = 100
    batch_size: int = 512
    early_stop_patience: int = 10


class _MLPNetwork:
    """Simple feedforward MLP (defers ``import torch`` until instantiation)."""

    def __new__(cls, config: MLPConfig) -> nn.Module:
        import torch.nn as nn

        class _Network(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                layers: list[nn.Module] = []
                prev_dim = config.input_dim

                activation_cls = nn.ReLU if config.activation == "relu" else nn.Tanh

                for hidden_dim in config.hidden_dims:
                    layers.append(nn.Linear(prev_dim, hidden_dim))
                    layers.append(activation_cls())
                    layers.append(nn.Dropout(config.dropout))
                    prev_dim = hidden_dim

                layers.append(nn.Linear(prev_dim, 1))
                self.net = nn.Sequential(*layers)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.net(x).squeeze(-1)

        return _Network()


class MLPModel(TorchTabularModel[MLPConfig]):
    """PyTorch MLP wrapper satisfying the PredictionModel protocol."""

    _config_cls = MLPConfig
    _no_importance_reason = (
        "MLP has no native feature-importance measure and is not an end-to-end-tested backend."
    )

    def _build_network(self) -> nn.Module:
        return _MLPNetwork(self._config)

    @classmethod
    def _config_from_dict(cls, config_dict: dict) -> MLPConfig:
        config = super()._config_from_dict(config_dict)
        return replace(config, hidden_dims=tuple(config.hidden_dims))

    @property
    def model_type(self) -> str:
        return "mlp"
