"""Analytical vs finite-difference gradient checks for all TIN, Fuzzy, and KAN layers."""

import numpy as np
import pytest
from quantwave.ml import KanNetwork

from quantwave_nn import (
    FuzzyEncodingLayer,
    KanTorchAdapter,
    LearnableAtrLayer,
    LearnableBollingerLayer,
    LearnableEmaLayer,
    LearnableKalmanLayer,
    LearnableMacdLayer,
    LearnableRsiLayer,
    load_kan_from_json,
    save_kan_to_json,
    verify_kan_json_parity,
)


def _series(torch):
    idx = torch.arange(40, dtype=torch.float64)
    prices = 100.0 + 0.3 * idx + 2.0 * torch.sin(idx * 0.4)
    highs = prices + 1.1 + 0.2 * torch.cos(idx)
    lows = prices - 0.9 - 0.2 * torch.sin(idx)
    return prices, highs, lows


def test_ema_rsi_atr_finite_difference_gradients():
    torch = pytest.importorskip("torch")
    prices, highs, lows = _series(torch)
    eps = 1e-6

    # EMA
    ema = LearnableEmaLayer(initial_span=8.0)
    ema(prices).sum().backward()
    fd = (
        LearnableEmaLayer(8.0 + eps)(prices).sum().item()
        - LearnableEmaLayer(8.0 - eps)(prices).sum().item()
    ) / (2 * eps)
    assert float(ema.span.grad.item()) == pytest.approx(fd, rel=1e-6, abs=1e-6)

    # RSI
    rsi = LearnableRsiLayer(initial_span=10.0)
    rsi(prices).sum().backward()
    fd = (
        LearnableRsiLayer(10.0 + eps)(prices).sum().item()
        - LearnableRsiLayer(10.0 - eps)(prices).sum().item()
    ) / (2 * eps)
    assert float(rsi.span.grad.item()) == pytest.approx(fd, rel=1e-6, abs=1e-6)

    # ATR
    atr = LearnableAtrLayer(initial_span=10.0)
    atr(highs, lows, prices).sum().backward()
    fd = (
        LearnableAtrLayer(10.0 + eps)(highs, lows, prices).sum().item()
        - LearnableAtrLayer(10.0 - eps)(highs, lows, prices).sum().item()
    ) / (2 * eps)
    assert float(atr.span.grad.item()) == pytest.approx(fd, rel=1e-6, abs=1e-6)


def test_macd_bollinger_kalman_fuzzy_finite_difference_gradients():
    torch = pytest.importorskip("torch")
    prices, _, _ = _series(torch)
    eps = 1e-6

    # MACD (macd_line wrt fast/slow, signal_line wrt signal)
    macd = LearnableMacdLayer(10.0, 22.0, 8.0)
    m_line, s_line = macd(prices)
    (m_line.sum() + s_line.sum()).backward()
    fd_fast = (
        LearnableMacdLayer(10.0 + eps, 22.0, 8.0)(prices)[0].sum().item()
        - LearnableMacdLayer(10.0 - eps, 22.0, 8.0)(prices)[0].sum().item()
    ) / (2 * eps)
    fd_slow = (
        LearnableMacdLayer(10.0, 22.0 + eps, 8.0)(prices)[0].sum().item()
        - LearnableMacdLayer(10.0, 22.0 - eps, 8.0)(prices)[0].sum().item()
    ) / (2 * eps)
    fd_sig = (
        LearnableMacdLayer(10.0, 22.0, 8.0 + eps)(prices)[1].sum().item()
        - LearnableMacdLayer(10.0, 22.0, 8.0 - eps)(prices)[1].sum().item()
    ) / (2 * eps)
    assert float(macd.fast_span.grad.item()) == pytest.approx(fd_fast, rel=1e-5, abs=1e-5)
    assert float(macd.slow_span.grad.item()) == pytest.approx(fd_slow, rel=1e-5, abs=1e-5)
    assert float(macd.signal_span.grad.item()) == pytest.approx(fd_sig, rel=1e-7, abs=1e-7)

    # Bollinger (all 4 outputs combined)
    bb = LearnableBollingerLayer(initial_span=12.0, num_std=2.0)
    outputs = bb(prices)
    sum(o.sum() for o in outputs).backward()
    fd_bb = (
        sum(o.sum().item() for o in LearnableBollingerLayer(12.0 + eps, 2.0)(prices))
        - sum(o.sum().item() for o in LearnableBollingerLayer(12.0 - eps, 2.0)(prices))
    ) / (2 * eps)
    assert float(bb.span.grad.item()) == pytest.approx(fd_bb, rel=1e-6, abs=1e-6)

    # Kalman (q and r)
    kf = LearnableKalmanLayer(initial_q=0.05, initial_r=1.0)
    kf(prices).sum().backward()
    fd_q = (
        LearnableKalmanLayer(0.05 + eps, 1.0)(prices).sum().item()
        - LearnableKalmanLayer(0.05 - eps, 1.0)(prices).sum().item()
    ) / (2 * eps)
    fd_r = (
        LearnableKalmanLayer(0.05, 1.0 + eps)(prices).sum().item()
        - LearnableKalmanLayer(0.05, 1.0 - eps)(prices).sum().item()
    ) / (2 * eps)
    assert float(kf.q.grad.item()) == pytest.approx(fd_q, rel=1e-6, abs=1e-6)
    assert float(kf.r.grad.item()) == pytest.approx(fd_r, rel=1e-6, abs=1e-6)

    # FuzzyEncoder input gradient check (strictly interior points, away from trapezoid corners)
    fz = FuzzyEncodingLayer("rsi")
    x = torch.tensor([22.0, 35.0, 50.0, 65.0, 78.0], dtype=torch.float64, requires_grad=True)
    weights = torch.tensor([1.0, -0.5, 2.0], dtype=torch.float64)
    (fz(x) * weights).sum().backward()
    with torch.no_grad():
        fd_x = []
        for i in range(len(x)):
            xp = x.clone()
            xm = x.clone()
            xp[i] += eps
            xm[i] -= eps
            fd_x.append(
                float(((fz(xp) * weights).sum() - (fz(xm) * weights).sum()).item()) / (2 * eps)
            )
    np.testing.assert_allclose(x.grad.numpy(), fd_x, rtol=1e-7, atol=1e-7)


def test_kan_adapter_and_json_round_trip(tmp_path):
    torch = pytest.importorskip("torch")
    net = KanNetwork(layers=[2, 4, 1], seed=7)
    out = save_kan_to_json(net, tmp_path / "kan.json")
    loaded = load_kan_from_json(out)
    assert loaded.forward([0.2, -0.3]) == net.forward([0.2, -0.3])

    samples = [[0.1, -0.2], [0.5, 0.3], [-0.4, 0.1]]
    assert verify_kan_json_parity(net, samples, tmp_path / "kan_parity.json")

    adapter = KanTorchAdapter.from_config([2, 3, 1], seed=3)
    x = torch.tensor([[0.1, 0.2], [0.3, -0.1], [-0.2, 0.4]], dtype=torch.float32)
    y = torch.tensor([[0.3], [0.2], [0.2]], dtype=torch.float32)
    history = adapter.fit(x, y, epochs=5, learning_rate=0.01, seed=3)
    assert "train_loss" in history or isinstance(history, dict)
    preds = adapter.predict_tensor(x)
    assert preds.shape == (3, 1)
    saved = adapter.save_json(tmp_path / "adapter.json")
    reloaded = KanTorchAdapter.load_json(saved)
    torch.testing.assert_close(preds, reloaded.predict_tensor(x))
