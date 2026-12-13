"""Recurrent and attention decoders in PyTorch.

Imported lazily by the training script so the NumPy baselines stay usable
without a PyTorch install.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

__all__ = ["GRUDecoder", "AttentionDecoder", "build_model"]


class GRUDecoder(nn.Module):
    """GRU over a causal spike-history window.

    The window arrives as ``(batch, history_bins, n_neurons)``. A linear
    layer first projects the channels into a smaller embedding, which both
    regularises and reflects a real property of motor cortex: population
    activity during reaching lives on a low-dimensional manifold, far
    smaller than the channel count.

    Only the final hidden state is read out, since the window is built so
    that its last bin is the bin being predicted.
    """

    def __init__(
        self,
        n_neurons: int,
        *,
        n_outputs: int = 2,
        embed_dim: int = 64,
        hidden_dim: int = 128,
        n_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.embed = nn.Sequential(
            nn.Linear(n_neurons, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
        )
        self.gru = nn.GRU(
            embed_dim,
            hidden_dim,
            num_layers=n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_outputs),
        )

    def forward(self, x: Tensor) -> Tensor:
        h = self.embed(x)
        out, _ = self.gru(h)
        return self.head(out[:, -1, :])


class AttentionDecoder(nn.Module):
    """Small transformer encoder over the history window.

    Included to test whether attention buys anything over a GRU on windows
    this short. Often it does not, and that is a result worth reporting
    rather than hiding.
    """

    def __init__(
        self,
        n_neurons: int,
        *,
        n_outputs: int = 2,
        embed_dim: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        dropout: float = 0.2,
        max_len: int = 64,
    ) -> None:
        super().__init__()
        if embed_dim % n_heads != 0:
            raise ValueError(f"embed_dim {embed_dim} must divide by n_heads {n_heads}")

        self.embed = nn.Linear(n_neurons, embed_dim)
        # Learned positional encoding: windows are short and fixed-length,
        # so there is nothing to extrapolate to.
        self.pos = nn.Parameter(torch.zeros(1, max_len, embed_dim))
        nn.init.trunc_normal_(self.pos, std=0.02)

        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=n_heads,
            dim_feedforward=embed_dim * 4,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, n_outputs)

    def forward(self, x: Tensor) -> Tensor:
        seq_len = x.shape[1]
        if seq_len > self.pos.shape[1]:
            raise ValueError(
                f"window of {seq_len} bins exceeds max_len={self.pos.shape[1]}"
            )
        h = self.embed(x) + self.pos[:, :seq_len, :]
        h = self.encoder(h)
        return self.head(self.norm(h[:, -1, :]))


def build_model(name: str, n_neurons: int, **kwargs) -> nn.Module:
    """Construct a decoder by name."""
    models = {"gru": GRUDecoder, "attention": AttentionDecoder}
    if name not in models:
        raise ValueError(f"unknown model {name!r}; choose from {sorted(models)}")
    return models[name](n_neurons, **kwargs)
