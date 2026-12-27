"""Smoke and gradient-check tests for quantwave-nn."""

import numpy as np
import polars as pl
import pytest
from quantwave.ml import KanNetwork

from quantwave_nn import (
    CausalMHAttentionNet,
    Conv1dNet,
    LearnableEmaLayer,
    LearnableRsiLayer,
    LstmNet,
    MlpNet,
    RegimeGatedEnsemble,
    build_fold_data,
    load_kan_from_json,
    save_kan_to_json,
)


def test_build_fold_data_is_leak_free():
    rng = np.random.default_rng(123)
    n = 240
    sig = rng.normal(size=n)
    df = pl.DataFrame(
        {
            "f1": sig,
            "f2": sig + rng.normal(scale=0.01, size=n),
            "f3": rng.normal(size=n),
            "y": np.roll(sig, -1),
        }
    )
    fold = build_fold_data(
        df,
        feature_cols=["f1", "f2", "f3"],
        target_col="y",
        seq_len=12,
        layout="bar_major",
        n_splits=4,
        fold=1,
    )
    assert fold.x_train.ndim == 3
    assert fold.x_train.shape[1] == 12
    assert fold.x_test.ndim == 3
    assert np.isfinite(fold.x_train).all()
    assert np.isfinite(fold.x_test).all()
    assert all(s.mode == "eval" for s in fold.scalers)


def test_regime_gated_ensemble_and_kan_io(tmp_path):
    ens = RegimeGatedEnsemble()
    assert ens.predict([2.0, 2.0], [10.0, 20.0]) == pytest.approx(15.0)

    net = KanNetwork(layers=[2, 4, 1], seed=7)
    out = save_kan_to_json(net, tmp_path / "kan.json")
    loaded = load_kan_from_json(out)
    assert loaded.forward([0.2, -0.3]) == net.forward([0.2, -0.3])


def test_torch_models_and_tin_gradient_check():
    torch = pytest.importorskip("torch")

    x_bm = torch.randn(4, 12, 3)
    x_cm = x_bm.transpose(1, 2).contiguous()
    assert MlpNet(12, 3)(x_bm).shape == (4, 1)
    assert Conv1dNet(3)(x_cm).shape == (4, 1)
    assert LstmNet(3)(x_bm).shape == (4, 1)
    assert CausalMHAttentionNet(12, 3, d_model=16, n_heads=4)(x_bm).shape == (4, 1)

    prices = torch.linspace(100.0, 120.0, 30, dtype=torch.float64)
    ema = LearnableEmaLayer(initial_span=8.0)
    out = ema(prices)
    loss = out.sum()
    loss.backward()
    analytical = float(ema.span.grad.item())

    eps = 1e-6
    with torch.no_grad():
        ema_p = LearnableEmaLayer(initial_span=8.0 + eps)(prices).sum().item()
        ema_m = LearnableEmaLayer(initial_span=8.0 - eps)(prices).sum().item()
    fd = (ema_p - ema_m) / (2.0 * eps)
    assert analytical == pytest.approx(fd, rel=1e-6, abs=1e-6)

    rsi = LearnableRsiLayer(initial_span=10.0)
    r_out = rsi(prices + torch.sin(torch.arange(30, dtype=torch.float64)))
    r_out.sum().backward()
    assert np.isfinite(float(rsi.span.grad.item()))
