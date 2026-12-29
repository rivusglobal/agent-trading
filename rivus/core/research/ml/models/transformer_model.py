"""TransformerModel — PyTorch transformer-encoder wrapper implementing PredictionModel."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from rivus.core.research.ml.models.torch_tabular_model import TorchTabularModel

if TYPE_CHECKING:
    import torch
    import torch.nn as nn


@dataclass(frozen=True)
class TransformerConfig:
    """Configuration for the tabular transformer model."""

    input_dim: int = 0
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 2
    dropout: float = 0.1
    learning_rate: float = 1e-3
    epochs: int = 100
    batch_size: int = 512
    early_stop_patience: int = 10


class _TransformerNetwork:
    """Feature-token transformer encoder with a mean-pooled regression head."""

    def __new__(cls, config: TransformerConfig) -> nn.Module:
        import torch
        import torch.nn as nn

        class _Network(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self._input_dim = config.input_dim
                self._d_model = config.d_model
                # One learned embedding vector per feature index; the input scalar scales it.
                self.feature_embedding = nn.Parameter(
                    torch.randn(config.input_dim, config.d_model) * 0.02
                )
                encoder_layer = nn.TransformerEncoderLayer(
                    d_model=config.d_model,
                    nhead=config.n_heads,
                    dim_feedforward=config.d_model * 2,
                    dropout=config.dropout,
                    batch_first=True,
                )
                self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=config.n_layers)
                self.head = nn.Linear(config.d_model, 1)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                # x: (batch, input_dim) -> tokens: (batch, input_dim, d_model)
                tokens = x.unsqueeze(-1) * self.feature_embedding.unsqueeze(0)
                encoded = self.encoder(tokens)
                pooled = encoded.mean(dim=1)
                return self.head(pooled).squeeze(-1)

        return _Network()


class TransformerModel(TorchTabularModel[TransformerConfig]):
    """PyTorch transformer wrapper satisfying the PredictionModel protocol."""

    _config_cls = TransformerConfig
    _no_importance_reason = (
        "Transformer has no native feature-importance measure and is not an end-to-end-tested "
        "backend."
    )

    def _build_network(self) -> nn.Module:
        return _TransformerNetwork(self._config)

    @property
    def model_type(self) -> str:
        return "transformer"
