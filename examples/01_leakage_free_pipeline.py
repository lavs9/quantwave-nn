"""Leakage-free multi-fold pipeline: triple-barrier labels -> purged CV -> DataLoaders."""

from __future__ import annotations

import polars as pl

from quantwave_nn import build_all_folds, make_dataloaders, prepare_labels
from quantwave_nn.benchmark import generate_multi_regime_ohlcv


def main() -> None:
    df = generate_multi_regime_ohlcv(n=1200, seed=42)
    labeled, target_col, weights = prepare_labels(df, pt=0.015, sl=0.015, max_holding=10)
    labeled = labeled.with_columns(pl.Series("sample_weight", weights))

    folds = build_all_folds(
        labeled,
        feature_cols=["ret_1", "vol_20", "mom_5", "mom_20"],
        target_col=target_col,
        n_splits=4,
        seq_len=16,
        embargo=0.02,
        scaler_kind="rolling_zscore",
        strict_causal_prefix=True,
        sample_weight_col="sample_weight",
    )

    for idx, fold in enumerate(folds):
        print(
            f"fold={idx} features={fold.selected_features} "
            f"x_train={fold.x_train.shape} x_test={fold.x_test.shape} "
            f"scaler_fit_end={fold.scaler_fit_end}"
        )

    train_loader, test_loader = make_dataloaders(folds[1], batch_size=32, shuffle_train=False)
    xb, yb, wb = next(iter(train_loader))
    print(f"first batch: x={tuple(xb.shape)} y={tuple(yb.shape)} w={tuple(wb.shape)}")
    print(f"test batches: {len(test_loader)}")


if __name__ == "__main__":
    main()
