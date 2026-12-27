"""Reference PyTorch architectures fixing look-ahead and positional-encoding flaws.

- ``MlpNet``: flattened baseline with ``LayerNorm`` + ``SiLU`` + optional dropout.
- ``Conv1dNet``: strictly **causal left-padded** channel-major ``(B, F, T)`` CNN.
- ``LstmNet``: multi-layer lean recurrent head with optional dropout.
- ``CausalMHAttentionNet``: sinusoidal (+ optional cyclical) positional encoding,
  causal attention mask, and optional key-padding mask.
- ``TinStemNet``: learnable QuantWave ``TIN`` indicator stem + sequence backbone.
- ``RegimeGatedEnsemble``: batched PyTorch MoE gating (and scalar helper) weighted
  by QuantWave calibrated regime probabilities.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

from quantwave.ml import (
    normalize_regime_probs,
    route_regime_experts,
    sinusoidal_position_encoding,
)

from .tin_layers import FuzzyEncodingLayer, LearnableEmaLayer, LearnableRsiLayer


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

    def __new__(
        cls,
        seq_len: int,
        num_features: int,
        hidden: int = 64,
        out_dim: int = 1,
        dropout: float = 0.0,
        num_layers: int = 2,
    ) -> Any:
        torch = _require_torch()
        nn = torch.nn
        base_mod: Any = nn.Module

        class _Net(base_mod):
            def __init__(self) -> None:
                super().__init__()
                layers: list[Any] = [nn.Flatten()]
                in_dim = seq_len * num_features
                for _ in range(max(1, num_layers)):
                    layers.append(nn.Linear(in_dim, hidden))
                    layers.append(nn.LayerNorm(hidden))
                    layers.append(nn.SiLU())
                    if dropout > 0.0:
                        layers.append(nn.Dropout(dropout))
                    in_dim = hidden
                layers.append(nn.Linear(in_dim, out_dim))
                self.net = nn.Sequential(*layers)

            def forward(self, x: Any) -> Any:
                return self.net(x)

        return _Net()


class Conv1dNet:
    """Strictly causal (left-padded) channel-major ``(batch, features, seq_len)`` 1D CNN."""

    def __new__(
        cls,
        num_features: int,
        channels: int = 16,
        out_dim: int = 1,
        kernel_size: int = 3,
        num_layers: int = 2,
        dropout: float = 0.0,
    ) -> Any:
        torch = _require_torch()
        nn = torch.nn
        base_mod: Any = nn.Module
        functional = torch.nn.functional

        class _CausalConvBlock(base_mod):
            def __init__(self, in_ch: int, out_ch: int, k: int, dilation: int = 1) -> None:
                super().__init__()
                self.left_pad = (k - 1) * dilation
                self.conv = nn.Conv1d(in_ch, out_ch, kernel_size=k, dilation=dilation)
                self.act = nn.SiLU()
                self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
                self.residual = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

            def forward(self, x: Any) -> Any:
                padded = functional.pad(x, (self.left_pad, 0))
                h = self.drop(self.act(self.conv(padded)))
                return h + self.residual(x)

        class _Net(base_mod):
            def __init__(self) -> None:
                super().__init__()
                blocks: list[Any] = []
                in_ch = num_features
                for layer_idx in range(max(1, num_layers)):
                    blocks.append(
                        _CausalConvBlock(in_ch, channels, kernel_size, dilation=2**layer_idx)
                    )
                    in_ch = channels
                self.blocks = nn.Sequential(*blocks)
                self.head = nn.Linear(channels, out_dim)

            def forward_sequence(self, x: Any) -> Any:
                # x: (B, F, T) -> (B, C, T) strictly causal per time step
                return self.blocks(x)

            def forward(self, x: Any) -> Any:
                # Use the last causal step so earlier/later masking stays exact.
                h = self.blocks(x)
                return self.head(h[:, :, -1])

        return _Net()


class LstmNet:
    """Lean multi-layer LSTM backbone without bloated trailing dense tails."""

    def __new__(
        cls,
        num_features: int,
        hidden: int = 40,
        out_dim: int = 1,
        num_layers: int = 1,
        dropout: float = 0.0,
    ) -> Any:
        torch = _require_torch()
        nn = torch.nn
        base_mod: Any = nn.Module

        class _Net(base_mod):
            def __init__(self) -> None:
                super().__init__()
                lstm_drop = dropout if num_layers > 1 else 0.0
                self.lstm = nn.LSTM(
                    input_size=num_features,
                    hidden_size=hidden,
                    num_layers=num_layers,
                    batch_first=True,
                    dropout=lstm_drop,
                )
                self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
                self.head = nn.Linear(hidden, out_dim)

            def forward(self, x: Any) -> Any:
                # x: (B, T, F)
                out, _ = self.lstm(x)
                return self.head(self.drop(out[:, -1, :]))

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
        num_layers: int = 1,
        dropout: float = 0.0,
        extra_pos_dim: int = 0,
    ) -> Any:
        torch = _require_torch()
        nn = torch.nn
        base_mod: Any = nn.Module

        class _Net(base_mod):
            def __init__(self) -> None:
                super().__init__()
                self.proj = nn.Linear(num_features, d_model)
                self.extra_pos_proj = (
                    nn.Linear(extra_pos_dim, d_model) if extra_pos_dim > 0 else None
                )
                pe = torch.tensor(
                    sinusoidal_position_encoding(seq_len, d_model), dtype=torch.float32
                ).reshape(1, seq_len, d_model)
                self.register_buffer("pos_enc", pe)
                layer = nn.TransformerEncoderLayer(
                    d_model=d_model,
                    nhead=n_heads,
                    dim_feedforward=d_model * 4,
                    dropout=dropout,
                    activation="gelu",
                    batch_first=True,
                )
                self.encoder = nn.TransformerEncoder(layer, num_layers=max(1, num_layers))
                self.head = nn.Linear(d_model, out_dim)

            def forward(
                self,
                x: Any,
                extra_pos: Any = None,
                src_key_padding_mask: Any = None,
            ) -> Any:
                # x: (B, T, F)
                t = x.shape[1]
                h = self.proj(x) + self.pos_enc[:, :t, :]
                if self.extra_pos_proj is not None and extra_pos is not None:
                    h = h + self.extra_pos_proj(extra_pos[:, :t, :])
                causal_mask = torch.triu(
                    torch.ones(t, t, dtype=torch.bool, device=x.device), diagonal=1
                )
                h = self.encoder(
                    h,
                    mask=causal_mask,
                    src_key_padding_mask=src_key_padding_mask,
                )
                return self.head(h[:, -1, :])

        return _Net()


class TinStemNet:
    """End-to-end learnable TIN indicator stem (EMA + RSI + optional Fuzzy) + backbone."""

    def __new__(
        cls,
        seq_len: int,
        num_extra_features: int = 0,
        backbone: Literal["lstm", "conv1d", "attention", "mlp"] = "lstm",
        hidden: int = 32,
        out_dim: int = 1,
        use_fuzzy_rsi: bool = False,
        dropout: float = 0.0,
    ) -> Any:
        torch = _require_torch()
        nn = torch.nn
        base_mod: Any = nn.Module

        class _Net(base_mod):
            def __init__(self) -> None:
                super().__init__()
                self.ema = LearnableEmaLayer(initial_span=8.0)
                self.rsi = LearnableRsiLayer(initial_span=14.0)
                self.fuzzy_rsi = FuzzyEncodingLayer("rsi") if use_fuzzy_rsi else None
                stem_dim = 2 + (self.fuzzy_rsi.num_terms if self.fuzzy_rsi is not None else 0)
                in_dim = stem_dim + num_extra_features
                self.backbone_name = backbone
                self.backbone: Any
                if backbone == "lstm":
                    self.backbone = LstmNet(in_dim, hidden=hidden, out_dim=out_dim, dropout=dropout)
                elif backbone == "conv1d":
                    self.backbone = Conv1dNet(
                        in_dim, channels=hidden, out_dim=out_dim, dropout=dropout
                    )
                elif backbone == "attention":
                    n_heads = 4 if hidden % 4 == 0 else 2 if hidden % 2 == 0 else 1
                    self.backbone = CausalMHAttentionNet(
                        seq_len,
                        in_dim,
                        d_model=hidden,
                        n_heads=n_heads,
                        out_dim=out_dim,
                        dropout=dropout,
                    )
                elif backbone == "mlp":
                    self.backbone = MlpNet(
                        seq_len, in_dim, hidden=hidden, out_dim=out_dim, dropout=dropout
                    )
                else:
                    raise ValueError(f"Unknown backbone: {backbone!r}")

            def forward(self, prices: Any, extra_features: Any = None) -> Any:
                # prices: (B, T), extra_features: optional (B, T, F_extra)
                b = prices.shape[0]
                stem_rows: list[Any] = []
                for i in range(b):
                    p = prices[i]
                    ema_norm = (p - self.ema(p).to(p.dtype)) / (p.abs().clamp_min(1e-6))
                    rsi_val = self.rsi(p).to(p.dtype)
                    parts = [ema_norm.unsqueeze(-1), (rsi_val / 100.0).unsqueeze(-1)]
                    if self.fuzzy_rsi is not None:
                        parts.append(self.fuzzy_rsi(rsi_val))
                    stem_rows.append(torch.cat(parts, dim=-1))
                x = torch.stack(stem_rows, dim=0)
                if extra_features is not None:
                    x = torch.cat([x, extra_features], dim=-1)
                if self.backbone_name == "conv1d":
                    x = x.transpose(1, 2).contiguous()
                return self.backbone(x)

        return _Net()


class RegimeGatedEnsemble:
    """Routes scalar or batched expert predictions via QuantWave regime-probability gating."""

    def __init__(self, num_regimes: int | None = None) -> None:
        self.num_regimes = num_regimes

    def predict(self, regime_probs: Sequence[float], expert_outputs: Sequence[float]) -> float:
        """Scalar inference routed via ``quantwave.ml.route_regime_experts``."""
        return route_regime_experts(regime_probs, expert_outputs)

    def forward_batch(self, regime_probs: Any, expert_outputs: Any) -> Any:
        """Batched tensor gating: ``(B, K)`` probs × ``(B, K, ...)`` expert predictions."""
        torch = _require_torch()
        if not isinstance(regime_probs, torch.Tensor):
            normed = [normalize_regime_probs(row) for row in regime_probs]
            probs = torch.tensor(normed, dtype=torch.float32)
        else:
            probs = regime_probs.clamp_min(0.0)
            denom = probs.sum(dim=-1, keepdim=True)
            uniform = torch.full_like(probs, 1.0 / probs.shape[-1])
            probs = torch.where(denom > 1e-12, probs / denom.clamp_min(1e-12), uniform)
        experts = (
            expert_outputs
            if isinstance(expert_outputs, torch.Tensor)
            else torch.tensor(expert_outputs, dtype=probs.dtype, device=probs.device)
        )
        while probs.ndim < experts.ndim:
            probs = probs.unsqueeze(-1)
        return (probs * experts).sum(dim=1)

    def __call__(self, regime_probs: Any, expert_outputs: Any) -> Any:
        return self.forward_batch(regime_probs, expert_outputs)
