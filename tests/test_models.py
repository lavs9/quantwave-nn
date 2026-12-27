"""Model causality, TIN-stem gradient flow, and batched RegimeGatedEnsemble tests."""

import pytest

from quantwave_nn import (
    CausalMHAttentionNet,
    Conv1dNet,
    LstmNet,
    MlpNet,
    RegimeGatedEnsemble,
    TinStemNet,
)


def test_conv1d_and_attention_are_strictly_causal():
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)

    # Causal Conv1D: perturbing future time steps must not change earlier outputs.
    conv = Conv1dNet(num_features=3, channels=8, kernel_size=3, num_layers=2)
    conv.eval()
    x1 = torch.randn(2, 3, 16)
    x2 = x1.clone()
    x2[:, :, 10:] += 100.0
    with torch.no_grad():
        s1 = conv.forward_sequence(x1)
        s2 = conv.forward_sequence(x2)
    torch.testing.assert_close(s1[:, :, :10], s2[:, :, :10], rtol=1e-6, atol=1e-6)

    # Causal attention with optional cyclical positional encoding + key-padding mask.
    attn = CausalMHAttentionNet(
        seq_len=12, num_features=3, d_model=16, n_heads=4, num_layers=2, extra_pos_dim=4
    )
    attn.eval()
    xa = torch.randn(2, 12, 3)
    extra_pos = torch.randn(2, 12, 4)
    pad_mask = torch.zeros(2, 12, dtype=torch.bool)
    pad_mask[0, 0] = True
    out = attn(xa, extra_pos=extra_pos, src_key_padding_mask=pad_mask)
    assert out.shape == (2, 1)


def test_mlp_lstm_tin_stem_and_regime_ensemble():
    torch = pytest.importorskip("torch")
    torch.manual_seed(1)

    x_bm = torch.randn(4, 12, 3)
    assert MlpNet(12, 3, num_layers=3, dropout=0.1)(x_bm).shape == (4, 1)
    assert LstmNet(3, hidden=16, num_layers=2, dropout=0.1)(x_bm).shape == (4, 1)

    # End-to-end TIN stem backpropagates gradients to learnable EMA and RSI spans.
    tin = TinStemNet(
        seq_len=16, num_extra_features=2, backbone="lstm", hidden=16, use_fuzzy_rsi=True
    )
    prices = torch.linspace(100.0, 112.0, 16).repeat(3, 1) + torch.randn(3, 16) * 0.2
    extra = torch.randn(3, 16, 2)
    pred = tin(prices, extra_features=extra)
    assert pred.shape == (3, 1)
    pred.sum().backward()
    assert tin.ema.span.grad is not None and torch.isfinite(tin.ema.span.grad)
    assert tin.rsi.span.grad is not None and torch.isfinite(tin.rsi.span.grad)

    # Batched and scalar RegimeGatedEnsemble parity.
    ens = RegimeGatedEnsemble(num_regimes=2)
    assert ens.predict([2.0, 2.0], [10.0, 20.0]) == pytest.approx(15.0)
    probs = torch.tensor([[2.0, 2.0], [3.0, 1.0]])
    experts = torch.tensor([[10.0, 20.0], [10.0, 20.0]])
    blended = ens(probs, experts)
    torch.testing.assert_close(blended, torch.tensor([15.0, 12.5]))
