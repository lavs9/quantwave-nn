"""Reference PyTorch architectures fixing the book's architectural flaws.

- ``MlpNet``: flattened baseline with proper ``LayerNorm`` + ``SiLU`` (Swish).
- ``Conv1dNet``: channel-major ``(batch, features, seq_len)`` conv (no row-seam leak).
- ``LstmNet``: lean recurrent head without bloated dense tails (book Ch 4.2 winner).
- ``CausalMHAttentionNet``: **sinusoidal positional encoding** + **causal mask**
  (fixing Ch 5's permutation-invariant ring buffer and missing mask).
- ``RegimeGatedEnsemble``: MoE gating weighted by QuantWave regime probabilities.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from quantwave.ml import route_regime_experts, sinusoidal_position_encoding


def _require_torch() -> Any:
    try:
        import torch

        return torch
    except ImportError as exc:
        raise ImportError(
            "PyTorch is required for quantwave_nn.models. "
            "Install with `pip install 'quantwave-nn[torch]'`."
        ) from exc


class MlpNet:
    """Flattened ``(batch, seq_len, features)`` -> ``(batch, out_dim)`` MLP baseline."""

    def __new__(cls, seq_len: int, num_features: int, hidden: int = 64, out_dim: int = 1):
        torch = _require_torch()
        nn = torch.nn

        class _Net(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.net = nn.Sequential(
                    nn.Flatten(),
                    nn.Linear(seq_len * num_features, hidden),
                    nn.LayerNorm(hidden),
                    nn.SiLU(),
                    nn.Linear(hidden, hidden),
                    nn.LayerNorm(hidden),
                    nn.SiLU(),
                    nn.Linear(hidden, out_dim),
                )

            def forward(self, x: Any) -> Any:
                return self.net(x)

        return _Net()


class Conv1dNet:
    """Channel-major ``(batch, features, seq_len)`` temporal 1D CNN."""

    def __new__(cls, num_features: int, channels: int = 16, out_dim: int = 1):
        torch = _require_torch()
        nn = torch.nn

        class _Net(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.conv = nn.Sequential(
                    nn.Conv1d(num_features, channels, kernel_size=3, padding=1),
                    nn.SiLU(),
                    nn.Conv1d(channels, channels, kernel_size=3, padding=1),
                    nn.SiLU(),
                    nn.AdaptiveAvgPool1d(1),
                )
                self.head = nn.Linear(channels, out_dim)

            def forward(self, x: Any) -> Any:
                # x: (B, F, T)
                return self.head(self.conv(x).squeeze(-1))

        return _Net()


class LstmNet:
    """Lean LSTM backbone without heavy trailing MLP layers."""

    def __new__(cls, num_features: int, hidden: int = 40, out_dim: int = 1):
        torch = _require_torch()
        nn = torch.nn

        class _Net(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.lstm = nn.LSTM(input_size=num_features, hidden_size=hidden, batch_first=True)
                self.head = nn.Linear(hidden, out_dim)

            def forward(self, x: Any) -> Any:
                # x: (B, T, F)
                out, _ = self.lstm(x)
                return self.head(out[:, -1, :])

        return _Net()


class CausalMHAttentionNet:
    """Causal Multi-Head Self-Attention encoder with QuantWave sinusoidal positional encoding."""

    def __new__(
        cls,
        seq_len: int,
        num_features: int,
        d_model: int = 32,
        n_heads: int = 4,
        out_dim: int = 1,
    ):
        torch = _require_torch()
        nn = torch.nn

        class _Net(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.proj = nn.Linear(num_features, d_model)
                pe = torch.tensor(
                    sinusoidal_position_encoding(seq_len, d_model), dtype=torch.float32
                ).reshape(1, seq_len, d_model)
                self.register_buffer("pos_enc", pe)
                layer = nn.TransformerEncoderLayer(
                    d_model=d_model,
                    nhead=n_heads,
                    dim_feedforward=d_model * 4,
                    activation="gelu",
                    batch_first=True,
                )
                self.encoder = nn.TransformerEncoder(layer, num_layers=1)
                self.head = nn.Linear(d_model, out_dim)

            def forward(self, x: Any) -> Any:
                # x: (B, T, F)
                t = x.shape[1]
                h = self.proj(x) + self.pos_enc[:, :t, :]
                causal_mask = torch.triu(
                    torch.ones(t, t, dtype=torch.bool, device=x.device), diagonal=1
                )
                h = self.encoder(h, mask=causal_mask)
                return self.head(h[:, -1, :])

        return _Net()


class RegimeGatedEnsemble:
    """Routes scalar expert predictions via QuantWave's calibrated regime-probability gating."""

    def predict(self, regime_probs: Sequence[float], expert_outputs: Sequence[float]) -> float:
        return route_regime_experts(regime_probs, expert_outputs)
