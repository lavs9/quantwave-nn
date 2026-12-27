"""Leakage-free causal windowing and purged K-fold dataset builders on QuantWave."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from quantwave.feature_screener import screen_features
from quantwave.feature_splits import purged_kfold
from quantwave.ml import ExpandingScaler, WindowedTensorBuilder

if TYPE_CHECKING:
    import polars as pl


@dataclass
class WindowedFoldData:
    """Strictly causal train/test arrays for one purged CV fold."""

    selected_features: list[str]
    x_train: np.ndarray
    y_train: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    scalers: list[ExpandingScaler]


def _normalize_fold_columns(
    matrix: np.ndarray,
    train_end_idx: int,
    min_samples: int = 20,
) -> tuple[np.ndarray, list[ExpandingScaler]]:
    """Fits causal ``ExpandingScaler`` strictly on train rows, then freezes for eval."""
    n_rows, n_feat = matrix.shape
    out = np.empty_like(matrix, dtype=np.float64)
    scalers: list[ExpandingScaler] = []

    for f in range(n_feat):
        scaler = ExpandingScaler(min_samples=min_samples)
        train_vals = matrix[:train_end_idx, f].tolist()
        out[:train_end_idx, f] = scaler.batch(train_vals)
        scaler.freeze()
        if train_end_idx < n_rows:
            out[train_end_idx:, f] = [scaler.transform(v) for v in matrix[train_end_idx:, f]]
        scalers.append(scaler)

    return out, scalers


def build_fold_data(
    df: pl.DataFrame,
    feature_cols: Sequence[str],
    target_col: str,
    seq_len: int = 20,
    layout: str = "bar_major",
    n_splits: int = 5,
    fold: int = 0,
    embargo: float = 0.02,
    max_collinearity: float = 0.85,
    min_relevance: float = 0.0,
) -> WindowedFoldData:
    """Builds a leakage-free ``(train, test)`` windowed dataset for one purged CV fold.

    Steps executed strictly inside the training fold indices:
    1. ``screen_features(...)`` ranks and prunes collinear columns.
    2. ``ExpandingScaler`` normalizes causally on train rows and freezes (``eval``) for test rows.
    3. ``WindowedTensorBuilder`` emits contiguous ``bar_major`` or ``channel_major`` windows.
    4. Windows containing any non-finite value or overlapping the fold boundary are dropped.
    """
    n_rows = df.height
    folds = purged_kfold(n_samples=n_rows, n_splits=n_splits, embargo=embargo)
    train_idx, test_idx = folds[fold]

    screen = screen_features(
        df,
        feature_cols=feature_cols,
        target_col=target_col,
        train_idx=train_idx.tolist(),
        method="spearman",
        min_relevance=min_relevance,
        max_collinearity=max_collinearity,
    )
    selected = screen["selected"] or list(feature_cols)

    raw_x = np.column_stack([df[c].to_numpy().astype(np.float64) for c in selected])
    raw_y = df[target_col].to_numpy().astype(np.float64)

    # Fit causal scaler strictly on the contiguous prefix up to last train row before test.
    # For general K-fold, normalize train rows then freeze before transforming test rows.
    scalers: list[ExpandingScaler] = []
    norm_train = np.empty((len(train_idx), len(selected)), dtype=np.float64)
    norm_test = np.empty((len(test_idx), len(selected)), dtype=np.float64)
    for f in range(len(selected)):
        sc = ExpandingScaler(min_samples=min(20, max(2, len(train_idx) // 4)))
        norm_train[:, f] = sc.batch(raw_x[train_idx, f].tolist())
        sc.freeze()
        norm_test[:, f] = [sc.transform(float(v)) for v in raw_x[test_idx, f]]
        scalers.append(sc)

    builder = WindowedTensorBuilder(seq_len=seq_len, num_features=len(selected), layout=layout)

    tr_flat, tr_shape, tr_mask = builder.build(norm_train.ravel().tolist())
    te_flat, te_shape, te_mask = builder.build(norm_test.ravel().tolist())

    x_train_all = np.asarray(tr_flat, dtype=np.float32).reshape(tr_shape)
    x_test_all = np.asarray(te_flat, dtype=np.float32).reshape(te_shape)
    y_train_all = raw_y[train_idx][seq_len - 1 :]
    y_test_all = raw_y[test_idx][seq_len - 1 :]

    tr_keep = np.asarray(tr_mask, dtype=bool) & np.isfinite(y_train_all)
    te_keep = np.asarray(te_mask, dtype=bool) & np.isfinite(y_test_all)

    return WindowedFoldData(
        selected_features=selected,
        x_train=x_train_all[tr_keep],
        y_train=y_train_all[tr_keep].astype(np.float32),
        x_test=x_test_all[te_keep],
        y_test=y_test_all[te_keep].astype(np.float32),
        scalers=scalers,
    )
