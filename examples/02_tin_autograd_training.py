"""Training learnable QuantWave TIN layers with exact analytical autograd gradients."""

from __future__ import annotations

import torch

from quantwave_nn import (
    FuzzyEncodingLayer,
    LearnableEmaLayer,
    LearnableKalmanLayer,
    LearnableRsiLayer,
)


def main() -> None:
    torch.manual_seed(0)
    t = torch.linspace(0.0, 12.0, 200)
    prices = 100.0 + 3.0 * torch.sin(t) + 0.1 * t + 0.25 * torch.randn_like(t)

    # Target: recover a smooth EMA(span=20) series by learning the span from data.
    with torch.no_grad():
        target = LearnableEmaLayer(initial_span=20.0)(prices)

    ema = LearnableEmaLayer(initial_span=6.0)
    opt = torch.optim.Adam(ema.parameters(), lr=0.4)
    for step in range(40):
        opt.zero_grad()
        loss = (ema(prices) - target).pow(2).mean()
        loss.backward()
        opt.step()
        if step in (0, 19, 39):
            print(f"step={step:2d} loss={loss.item():.6f} learned_span={ema.span.item():.3f}")

    # Inspect RSI + fuzzy membership encoding with exact input gradients.
    rsi_layer = LearnableRsiLayer(initial_span=14.0)
    fuzzy_rsi = FuzzyEncodingLayer("rsi")
    rsi_vals = rsi_layer(prices)
    memberships = fuzzy_rsi(rsi_vals)
    print(f"fuzzy_rsi terms={fuzzy_rsi.term_names} shape={tuple(memberships.shape)}")

    # Tune Kalman process/measurement noise against noisy observations.
    kalman = LearnableKalmanLayer(initial_q=0.05, initial_r=2.0)
    est = kalman(prices)
    k_loss = (est - target).pow(2).mean()
    k_loss.backward()
    print(f"kalman q_grad={kalman.q.grad.item():.6e} r_grad={kalman.r.grad.item():.6e}")


if __name__ == "__main__":
    main()
