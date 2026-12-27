"""Leakage-free benchmark comparing MLP, Causal Conv1D, LSTM, Attention, and TinStemNet.

Uses:
- Multi-regime synthetic OHLCV (trending bull, high-vol chop, mean-reverting bear)
  or any user-supplied CSV/Parquet file via ``--data``.
- ``triple_barrier`` labels and ``sample_weights`` via ``prepare_labels``.
- ``purged_kfold`` with strict pre-test causal scaler fitting.
- Mini-batch ``AdamW`` + cosine LR + validation early stopping.
- Out-of-sample strategy returns scored with QuantWave ``PSR``, ``DSR``, and ``PBO``.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch
from quantwave import _backtest as bt
from quantwave.feature_labels import forward_returns

from .datasets import (
    WindowedFoldData,
    build_fold_data,
    make_dataloaders,
    prepare_labels,
)
from .models import (
    CausalMHAttentionNet,
    Conv1dNet,
    LstmNet,
    MlpNet,
    RegimeGatedEnsemble,
    TinStemNet,
)


@dataclass
class ModelBenchmarkResult:
    """Out-of-sample metrics for one architecture across purged CV folds."""

    name: str
    accuracy: float
    oos_mse: float
    observed_sr: float
    psr: float
    dsr: float
    returns: list[float]


def generate_multi_regime_ohlcv(n: int = 1200, seed: int = 42) -> pl.DataFrame:
    """Generates a deterministic 3-regime synthetic OHLCV DataFrame."""
    rng = np.random.default_rng(seed)
    t1 = n // 3
    t2 = (2 * n) // 3
    rets = np.empty(n, dtype=np.float64)
    # Regime 0: steady bull trend
    rets[:t1] = rng.normal(loc=0.0012, scale=0.008, size=t1)
    # Regime 1: high-vol chop
    rets[t1:t2] = rng.normal(loc=0.0, scale=0.022, size=t2 - t1)
    # Regime 2: mean-reverting bear
    rets[t2:] = rng.normal(loc=-0.0008, scale=0.012, size=n - t2)

    close = 100.0 * np.exp(np.cumsum(rets))
    open_ = np.concatenate([[100.0], close[:-1]])
    spread = np.abs(rng.normal(scale=0.004, size=n)) * close
    volume = rng.lognormal(mean=10.0, sigma=0.4, size=n)

    ret_s = pl.Series(rets)
    df = pl.DataFrame(
        {
            "open": open_,
            "high": np.maximum(open_, close) + spread,
            "low": np.minimum(open_, close) - spread,
            "close": close,
            "volume": volume,
            "ret_1": rets,
            "vol_20": ret_s.rolling_std(20).fill_null(0.01),
            "mom_5": ret_s.rolling_sum(5).fill_null(0.0),
            "mom_20": ret_s.rolling_sum(20).fill_null(0.0),
        }
    )
    return forward_returns(df, horizons=(1,), price="close")


def load_ohlcv(path: str | Path) -> pl.DataFrame:
    """Loads OHLCV data from CSV or Parquet and derives baseline return/vol features."""
    p = Path(path)
    df = pl.read_parquet(p) if p.suffix == ".parquet" else pl.read_csv(p)
    if "ret_1" not in df.columns:
        df = df.with_columns(pl.col("close").log().diff().fill_null(0.0).alias("ret_1"))
    if "vol_20" not in df.columns:
        df = df.with_columns(pl.col("ret_1").rolling_std(20).fill_null(0.01).alias("vol_20"))
    if "mom_5" not in df.columns:
        df = df.with_columns(pl.col("ret_1").rolling_sum(5).fill_null(0.0).alias("mom_5"))
    if "mom_20" not in df.columns:
        df = df.with_columns(pl.col("ret_1").rolling_sum(20).fill_null(0.0).alias("mom_20"))
    if "fwd_ret_1" not in df.columns:
        df = forward_returns(df, horizons=(1,), price="close")
    return df


def _train_model(
    model: torch.nn.Module,
    fold: WindowedFoldData,
    epochs: int = 8,
    batch_size: int = 64,
    lr: float = 2e-3,
    is_tin: bool = False,
) -> tuple[np.ndarray, float]:
    torch.manual_seed(0)
    train_loader, _ = make_dataloaders(fold, batch_size=batch_size, shuffle_train=False)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    n_train = len(fold.x_train)
    val_start = max(1, int(n_train * 0.85))
    x_val = torch.from_numpy(fold.x_train[val_start:])
    y_val = torch.from_numpy(fold.y_train[val_start:]).unsqueeze(-1)
    best_val = float("inf")
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    def _call(m: torch.nn.Module, xb: torch.Tensor) -> torch.Tensor:
        if is_tin:
            return m(xb[:, :, 0], xb[:, :, 1:] if xb.shape[-1] > 1 else None)
        return m(xb)

    for _ in range(epochs):
        model.train()
        for xb, yb, wb in train_loader:
            opt.zero_grad()
            pred = _call(model, xb)
            mse_per_row = (pred - yb.unsqueeze(-1)).pow(2).squeeze(-1)
            loss = (mse_per_row * wb).sum() / wb.sum().clamp_min(1e-6)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            if len(x_val) > 0:
                val_loss = float((_call(model, x_val) - y_val).pow(2).mean().item())
                if val_loss < best_val:
                    best_val = val_loss
                    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        xte = torch.from_numpy(fold.x_test)
        preds = _call(model, xte).squeeze(-1).cpu().numpy()
        mse = float(np.mean((preds - fold.y_test) ** 2))
    return preds, mse


def run_benchmark(
    df: pl.DataFrame,
    feature_cols: Sequence[str] = ("ret_1", "vol_20", "mom_5", "mom_20"),
    seq_len: int = 16,
    n_splits: int = 4,
    fold_idx: int = 2,
    epochs: int = 8,
    pt: float = 0.015,
    sl: float = 0.015,
    max_holding: int = 10,
) -> tuple[list[ModelBenchmarkResult], dict[str, Any]]:
    """Runs the comparative leakage-free benchmark and computes PSR, DSR, and PBO."""
    labeled, target_col, weights = prepare_labels(
        df, price_col="close", pt=pt, sl=sl, max_holding=max_holding
    )
    labeled = labeled.with_columns(pl.Series("sample_weight", weights))

    bm = build_fold_data(
        labeled,
        feature_cols=feature_cols,
        target_col=target_col,
        seq_len=seq_len,
        layout="bar_major",
        n_splits=n_splits,
        fold=fold_idx,
        sample_weight_col="sample_weight",
        scaler_kind="rolling_zscore",
    )
    cm = build_fold_data(
        labeled,
        feature_cols=feature_cols,
        target_col=target_col,
        seq_len=seq_len,
        layout="channel_major",
        n_splits=n_splits,
        fold=fold_idx,
        sample_weight_col="sample_weight",
        scaler_kind="rolling_zscore",
    )
    n_feat = len(bm.selected_features)

    # Align strictly forward 1-bar returns for strategy PnL evaluation (T+1 execution).
    fwd_bm = build_fold_data(
        labeled,
        feature_cols=bm.selected_features,
        target_col="fwd_ret_1",
        seq_len=seq_len,
        layout="bar_major",
        n_splits=n_splits,
        fold=fold_idx,
        min_relevance=-1.0,
        max_collinearity=1.0,
        scaler_kind="rolling_zscore",
    )
    min_len = min(len(bm.y_test), len(fwd_bm.y_test))
    oos_fwd_ret = fwd_bm.y_test[:min_len]

    specs: list[tuple[str, torch.nn.Module, WindowedFoldData, bool]] = [
        ("MLP", MlpNet(seq_len, n_feat, hidden=32, dropout=0.1), bm, False),
        ("Conv1D", Conv1dNet(n_feat, channels=16, dropout=0.1), cm, False),
        ("LSTM", LstmNet(n_feat, hidden=24, dropout=0.1), bm, False),
        (
            "CausalMHAttention",
            CausalMHAttentionNet(seq_len, n_feat, d_model=16, n_heads=4, dropout=0.1),
            bm,
            False,
        ),
        (
            "TinStemLSTM",
            TinStemNet(seq_len, num_extra_features=max(0, n_feat - 1), backbone="lstm", hidden=16),
            bm,
            True,
        ),
    ]

    preds_by_model: dict[str, np.ndarray] = {}
    mse_by_model: dict[str, float] = {}
    for name, model, fold, is_tin in specs:
        preds, mse = _train_model(model, fold, epochs=epochs, is_tin=is_tin)
        preds_by_model[name] = preds[:min_len]
        mse_by_model[name] = mse

    # Regime-gated blend across base experts (equal regime priors if no external HMM supplied).
    ens = RegimeGatedEnsemble(num_regimes=4)
    expert_stack = np.stack(
        [
            preds_by_model["MLP"],
            preds_by_model["Conv1D"],
            preds_by_model["LSTM"],
            preds_by_model["CausalMHAttention"],
        ],
        axis=1,
    )
    uniform_probs = np.full((min_len, 4), 0.25, dtype=np.float32)
    ens_preds = ens.forward_batch(uniform_probs, expert_stack).cpu().numpy()
    preds_by_model["RegimeGatedEnsemble"] = ens_preds
    mse_by_model["RegimeGatedEnsemble"] = float(np.mean((ens_preds - bm.y_test[:min_len]) ** 2))

    # Build per-model OOS strategy returns (sign of prediction * next-bar return).
    trial_returns: list[list[float]] = []
    model_srs: list[float] = []
    raw_results: list[tuple[str, float, float, list[float], dict[str, Any]]] = []
    for name, preds in preds_by_model.items():
        pos = np.where(preds >= 0.0, 1.0, -1.0)
        strat_ret = (pos * oos_fwd_ret).astype(np.float64).tolist()
        acc = float(np.mean(np.sign(preds) == np.sign(bm.y_test[:min_len])))
        psr_out = bt.probabilistic_sharpe_ratio(strat_ret, benchmark_sr=0.0)
        trial_returns.append(strat_ret)
        model_srs.append(float(psr_out["observed_sr"]))
        raw_results.append((name, acc, mse_by_model[name], strat_ret, psr_out))

    sr_var = float(np.var(model_srs, ddof=1)) if len(model_srs) > 1 else 0.0
    n_trials = len(trial_returns)
    results: list[ModelBenchmarkResult] = []
    for name, acc, mse, strat_ret, psr_out in raw_results:
        dsr_out = bt.deflated_sharpe_ratio(strat_ret, n_trials=n_trials, sr_variance=sr_var)
        results.append(
            ModelBenchmarkResult(
                name=name,
                accuracy=acc,
                oos_mse=mse,
                observed_sr=float(psr_out["observed_sr"]),
                psr=float(psr_out["psr"]),
                dsr=float(dsr_out["dsr"]),
                returns=strat_ret,
            )
        )

    n_blocks = min(8, max(2, (min_len // 16) * 2))
    pbo_out = bt.probability_of_backtest_overfitting(trial_returns, n_blocks=n_blocks)
    return results, pbo_out


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Leakage-free quantwave-nn benchmark CLI.")
    parser.add_argument("--data", type=str, default=None, help="Optional CSV or Parquet OHLCV.")
    parser.add_argument("--rows", type=int, default=1200, help="Synthetic bar count.")
    parser.add_argument("--epochs", type=int, default=8, help="Training epochs per model.")
    args = parser.parse_args(argv)

    df = load_ohlcv(args.data) if args.data else generate_multi_regime_ohlcv(n=args.rows)
    results, pbo_out = run_benchmark(df, epochs=args.epochs)
    print(f"{'Model':22s} {'Acc':>7s} {'OOS MSE':>12s} {'Obs SR':>8s} {'PSR':>7s} {'DSR':>7s}")
    print("-" * 68)
    for r in results:
        print(
            f"{r.name:22s} {r.accuracy:7.3f} {r.oos_mse:12.5e} "
            f"{r.observed_sr:8.3f} {r.psr:7.3f} {r.dsr:7.3f}"
        )
    print(f"\nPBO={pbo_out['pbo']:.3f}  mean_logit={pbo_out['mean_logit']:.3f}")


if __name__ == "__main__":
    main()
