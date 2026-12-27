"""Reproducible leakage-free benchmark comparing MLP, Conv1D, LSTM, and Causal Attention."""

from __future__ import annotations

import numpy as np
import polars as pl
import torch
from quantwave.feature_labels import forward_returns

from .datasets import build_fold_data
from .models import CausalMHAttentionNet, Conv1dNet, LstmNet, MlpNet


def _synthetic_ohlcv(n: int = 1200, seed: int = 42) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    rets = rng.normal(loc=0.0002, scale=0.01, size=n)
    close = 100.0 * np.exp(np.cumsum(rets))
    open_ = np.concatenate([[100.0], close[:-1]])
    spread = np.abs(rng.normal(scale=0.005, size=n)) * close
    df = pl.DataFrame(
        {
            "open": open_,
            "high": np.maximum(open_, close) + spread,
            "low": np.minimum(open_, close) - spread,
            "close": close,
            "ret_1": rets,
            "vol_20": pl.Series(rets).rolling_std(20).fill_null(0.01),
            "mom_5": pl.Series(rets).rolling_sum(5).fill_null(0.0),
            "mom_20": pl.Series(rets).rolling_sum(20).fill_null(0.0),
        }
    )
    return forward_returns(df, horizons=(1,), price="close")


def _train_and_eval(
    model: torch.nn.Module,
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_te: np.ndarray,
    y_te: np.ndarray,
    epochs: int = 10,
) -> float:
    torch.manual_seed(0)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = torch.nn.MSELoss()
    xt = torch.from_numpy(x_tr)
    yt = torch.from_numpy(y_tr).unsqueeze(-1)
    xte = torch.from_numpy(x_te)
    yte = torch.from_numpy(y_te).unsqueeze(-1)

    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        loss = loss_fn(model(xt), yt)
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        return float(loss_fn(model(xte), yte).item())


def main() -> None:
    df = _synthetic_ohlcv()
    features = ["ret_1", "vol_20", "mom_5", "mom_20"]
    bm = build_fold_data(
        df, features, "fwd_ret_1", seq_len=16, layout="bar_major", n_splits=4, fold=2
    )
    cm = build_fold_data(
        df, features, "fwd_ret_1", seq_len=16, layout="channel_major", n_splits=4, fold=2
    )
    n_feat = len(bm.selected_features)

    results = {
        "MLP": _train_and_eval(
            MlpNet(16, n_feat, hidden=32), bm.x_train, bm.y_train, bm.x_test, bm.y_test
        ),
        "Conv1D": _train_and_eval(
            Conv1dNet(n_feat, channels=16), cm.x_train, cm.y_train, cm.x_test, cm.y_test
        ),
        "LSTM": _train_and_eval(
            LstmNet(n_feat, hidden=24), bm.x_train, bm.y_train, bm.x_test, bm.y_test
        ),
        "CausalMHAttention": _train_and_eval(
            CausalMHAttentionNet(16, n_feat, d_model=16, n_heads=4),
            bm.x_train,
            bm.y_train,
            bm.x_test,
            bm.y_test,
        ),
    }
    print(f"Selected features (fold-safe): {bm.selected_features}")
    for name, mse in results.items():
        print(f"{name:20s} test_mse={mse:.6e}")


if __name__ == "__main__":
    main()
