"""Causal backbone verification, cyclical positional encodings, TinStemNet, and MoE gating."""

from __future__ import annotations

import math

import torch

from quantwave_nn import (
    CausalMHAttentionNet,
    Conv1dNet,
    RegimeGatedEnsemble,
    TinStemNet,
    add_cyclical_encodings,
)


def main() -> None:
    torch.manual_seed(0)
    batch, seq_len, n_feat = 4, 16, 4

    # 1. Conv1dNet takes channel_major (B, F, T) and is strictly causal (left-padded).
    x_cm = torch.randn(batch, n_feat, seq_len)
    conv = Conv1dNet(num_features=n_feat, channels=16, kernel_size=3, num_layers=2)
    conv.eval()
    with torch.no_grad():
        seq_orig = conv.forward_sequence(x_cm)
        x_future_perturbed = x_cm.clone()
        x_future_perturbed[:, :, 8:] += 100.0
        seq_pert = conv.forward_sequence(x_future_perturbed)
        max_past_diff = (seq_orig[:, :, :8] - seq_pert[:, :, :8]).abs().max().item()
    print(f"Conv1dNet causality check (t < 8 max diff): {max_past_diff:.2e}")

    # 2. CausalMHAttentionNet with QuantWave cyclical session encodings.
    minute_of_day = [float(i * 5) for i in range(seq_len)]
    day_of_week = [float(i % 5) for i in range(seq_len)]
    phase = [2.0 * math.pi * i / seq_len for i in range(seq_len)]
    cyc = torch.from_numpy(add_cyclical_encodings(minute_of_day, day_of_week, phase))
    extra_pos = cyc.unsqueeze(0).expand(batch, -1, -1)

    attn = CausalMHAttentionNet(
        seq_len=seq_len,
        num_features=n_feat,
        d_model=16,
        n_heads=4,
        extra_pos_dim=cyc.shape[-1],
    )
    x_bm = torch.randn(batch, seq_len, n_feat)
    attn_out = attn(x_bm, extra_pos=extra_pos)
    print(f"CausalMHAttentionNet output shape: {tuple(attn_out.shape)}")

    # 3. TinStemNet: learnable EMA + RSI + Fuzzy RSI stem + LSTM backbone.
    prices = 100.0 + torch.cumsum(torch.randn(batch, seq_len) * 0.5, dim=1)
    extras = torch.randn(batch, seq_len, 2)
    tin = TinStemNet(seq_len=seq_len, num_extra_features=2, backbone="lstm", use_fuzzy_rsi=True)
    tin_out = tin(prices, extras)
    print(f"TinStemNet output shape: {tuple(tin_out.shape)}")

    # 4. RegimeGatedEnsemble: blend 3 regime-specialist experts.
    ens = RegimeGatedEnsemble(num_regimes=3)
    probs = torch.tensor([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1]])
    experts = torch.tensor([[[1.0], [0.0], [-1.0]], [[1.0], [0.5], [-1.0]]])
    blended = ens.forward_batch(probs, experts)
    print(f"RegimeGatedEnsemble output: {blended.squeeze(-1).tolist()}")


if __name__ == "__main__":
    main()
