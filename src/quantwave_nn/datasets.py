"""Leakage-free causal windowing, multi-asset, RevIN, DriftMonitor, and PyTorch DataLoaders."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from quantwave.feature_labels import meta_labels, sample_weights, triple_barrier
from quantwave.feature_screener import screen_features
from quantwave.feature_splits import purged_kfold
from quantwave.ml import (
    DriftMonitor,
    ExpandingScaler,
    RevIn,
    RollingRobustMad,
    RollingZScore,
    WindowedTensorBuilder,
    build_multi_asset_tensor,
    build_volume_bars,
    cyclical_session_encoding,
    phase_encoding,
)

if TYPE_CHECKING:
    import polars as pl

ScalerKind = Literal["expanding", "rolling_zscore", "rolling_mad", "revin"]
LabelMode = Literal["provided", "triple_barrier", "meta"]


@dataclass
class WindowedFoldData:
    """Strictly causal train/test arrays for one purged CV fold."""

    selected_features: list[str]
    x_train: np.ndarray
    y_train: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    scalers: list[Any]
    w_train: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float32))
    w_test: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float32))
    train_revin_stats: np.ndarray | None = None
    test_revin_stats: np.ndarray | None = None
    scaler_fit_end: int | None = None


def _make_scaler(kind: ScalerKind, train_len: int, rolling_period: int) -> Any:
    if kind == "expanding":
        return ExpandingScaler(min_samples=min(20, max(2, train_len // 4)))
    if kind == "rolling_zscore":
        return RollingZScore(period=max(2, min(rolling_period, train_len)))
    if kind == "rolling_mad":
        return RollingRobustMad(period=max(2, min(rolling_period, train_len)))
    raise ValueError(f"Unsupported stateful scaler kind: {kind!r}")


def _apply_revin_windows(
    x: np.ndarray,
    layout: str,
    eps: float = 1e-5,
) -> tuple[np.ndarray, np.ndarray]:
    """Applies per-window, per-feature ``RevIn`` normalization with exact saved stats."""
    revin = RevIn(eps=eps)
    out = np.empty_like(x, dtype=np.float32)
    if layout == "bar_major":
        n_win, _seq_len, n_feat = x.shape
        stats = np.empty((n_win, n_feat, 2), dtype=np.float64)
        for i in range(n_win):
            for f in range(n_feat):
                normed, (mu, sd) = revin.normalize_window(x[i, :, f].astype(np.float64).tolist())
                out[i, :, f] = np.asarray(normed, dtype=np.float32)
                stats[i, f, 0] = mu
                stats[i, f, 1] = sd
    else:
        n_win, n_feat, _seq_len = x.shape
        stats = np.empty((n_win, n_feat, 2), dtype=np.float64)
        for i in range(n_win):
            for f in range(n_feat):
                normed, (mu, sd) = revin.normalize_window(x[i, f, :].astype(np.float64).tolist())
                out[i, f, :] = np.asarray(normed, dtype=np.float32)
                stats[i, f, 0] = mu
                stats[i, f, 1] = sd
    return out, stats


def denormalize_revin_predictions(
    preds: np.ndarray,
    stats: np.ndarray,
    feature_idx: int = 0,
    eps: float = 1e-5,
) -> np.ndarray:
    """Inverts ``RevIn`` normalization using saved ``(mean, std)`` window stats."""
    revin = RevIn(eps=eps)
    arr = np.asarray(preds, dtype=np.float64).reshape(-1)
    out = np.empty_like(arr)
    for i, val in enumerate(arr):
        mu, sd = float(stats[i, feature_idx, 0]), float(stats[i, feature_idx, 1])
        out[i] = revin.denormalize_window([float(val)], (mu, sd))[0]
    return out


def prepare_labels(
    df: pl.DataFrame,
    price_col: str = "close",
    pt: float | str = 0.02,
    sl: float | str = 0.02,
    max_holding: int = 10,
    side_col: str | None = None,
    by: str | None = None,
) -> tuple[pl.DataFrame, str, np.ndarray]:
    """Adds triple-barrier (or meta-) labels and uniqueness-free sample weights."""
    labeled = triple_barrier(df, price=price_col, pt=pt, sl=sl, max_holding=max_holding, by=by)
    if side_col is not None:
        labeled = meta_labels(labeled, side_col=side_col, barrier_label_col="label")
        target_col = "meta_label"
    else:
        target_col = "label"
    raw_lbl = labeled["label"].to_list()
    weights = np.asarray(sample_weights(raw_lbl), dtype=np.float32)
    return labeled, target_col, weights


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
    scaler_kind: ScalerKind = "expanding",
    rolling_period: int = 60,
    strict_causal_prefix: bool = True,
    sample_weight_col: str | None = None,
    t1: np.ndarray | None = None,
) -> WindowedFoldData:
    """Builds a leakage-free ``(train, test)`` windowed dataset for one purged CV fold.

    Steps executed strictly without test-fold leakage:
    1. ``screen_features(...)`` ranks and prunes collinear columns on ``train_idx``.
    2. Stateful scaler fits strictly on the causal pre-test prefix of ``train_idx``
       when ``strict_causal_prefix=True`` and a pre-test prefix exists (falling
       back to all ``train_idx`` only for fold 0 when no pre-test rows exist),
       then freezes (``eval``) before transforming ``test_idx``. For ``revin``,
       each window is normalized independently per channel with saved stats.
    3. ``WindowedTensorBuilder`` emits contiguous ``bar_major`` or ``channel_major``
       windows; any window with non-finite features or target is dropped.
    """
    n_rows = df.height
    folds = purged_kfold(n_samples=n_rows, n_splits=n_splits, t1=t1, embargo=embargo)
    train_idx, test_idx = folds[fold]
    test_lo = int(test_idx[0])

    # Pre-test causal prefix avoids leaking post-test train statistics into eval.
    if strict_causal_prefix:
        prefix_idx = train_idx[train_idx < test_lo]
        fit_idx = prefix_idx if len(prefix_idx) > 0 else train_idx
    else:
        fit_idx = train_idx
    scaler_fit_end = int(fit_idx[-1]) if len(fit_idx) > 0 else None

    screen = screen_features(
        df,
        feature_cols=feature_cols,
        target_col=target_col,
        train_idx=fit_idx.tolist(),
        method="spearman",
        min_relevance=min_relevance,
        max_collinearity=max_collinearity,
    )
    selected = screen["selected"] or list(feature_cols)

    raw_x = np.column_stack([df[c].to_numpy().astype(np.float64) for c in selected])
    raw_y = df[target_col].to_numpy().astype(np.float64)
    if sample_weight_col is not None:
        raw_w = df[sample_weight_col].to_numpy().astype(np.float64)
    else:
        raw_w = np.ones(n_rows, dtype=np.float64)

    scalers: list[Any] = []
    if scaler_kind == "revin":
        norm_train_rows = raw_x[train_idx]
        norm_test_rows = raw_x[test_idx]
        scalers = [RevIn() for _ in selected]
    else:
        norm_train_rows = np.empty((len(train_idx), len(selected)), dtype=np.float64)
        norm_test_rows = np.empty((len(test_idx), len(selected)), dtype=np.float64)
        for f in range(len(selected)):
            sc = _make_scaler(scaler_kind, len(fit_idx), rolling_period)
            if strict_causal_prefix and len(fit_idx) < len(train_idx):
                sc.batch(raw_x[fit_idx, f].tolist())
                sc.freeze()
                norm_train_rows[:, f] = [sc.transform(float(v)) for v in raw_x[train_idx, f]]
            else:
                norm_train_rows[:, f] = sc.batch(raw_x[train_idx, f].tolist())
                sc.freeze()
            norm_test_rows[:, f] = [sc.transform(float(v)) for v in raw_x[test_idx, f]]
            scalers.append(sc)

    builder = WindowedTensorBuilder(seq_len=seq_len, num_features=len(selected), layout=layout)

    tr_flat, tr_shape, tr_mask = builder.build(norm_train_rows.ravel().tolist())
    te_flat, te_shape, te_mask = builder.build(norm_test_rows.ravel().tolist())

    x_train_all = np.asarray(tr_flat, dtype=np.float32).reshape(tr_shape)
    x_test_all = np.asarray(te_flat, dtype=np.float32).reshape(te_shape)
    y_train_all = raw_y[train_idx][seq_len - 1 :]
    y_test_all = raw_y[test_idx][seq_len - 1 :]
    w_train_all = raw_w[train_idx][seq_len - 1 :]
    w_test_all = raw_w[test_idx][seq_len - 1 :]

    tr_keep = np.asarray(tr_mask, dtype=bool) & np.isfinite(y_train_all) & np.isfinite(w_train_all)
    te_keep = np.asarray(te_mask, dtype=bool) & np.isfinite(y_test_all) & np.isfinite(w_test_all)

    x_train = x_train_all[tr_keep]
    x_test = x_test_all[te_keep]
    tr_stats = None
    te_stats = None
    if scaler_kind == "revin":
        x_train, tr_stats = _apply_revin_windows(x_train, layout=layout)
        x_test, te_stats = _apply_revin_windows(x_test, layout=layout)

    return WindowedFoldData(
        selected_features=selected,
        x_train=x_train,
        y_train=y_train_all[tr_keep].astype(np.float32),
        x_test=x_test,
        y_test=y_test_all[te_keep].astype(np.float32),
        scalers=scalers,
        w_train=w_train_all[tr_keep].astype(np.float32),
        w_test=w_test_all[te_keep].astype(np.float32),
        train_revin_stats=tr_stats,
        test_revin_stats=te_stats,
        scaler_fit_end=scaler_fit_end,
    )


def build_all_folds(
    df: pl.DataFrame,
    feature_cols: Sequence[str],
    target_col: str,
    n_splits: int = 5,
    **kwargs: Any,
) -> list[WindowedFoldData]:
    """Builds leakage-free ``WindowedFoldData`` for every fold in ``purged_kfold``."""
    return [
        build_fold_data(
            df,
            feature_cols=feature_cols,
            target_col=target_col,
            n_splits=n_splits,
            fold=fold_idx,
            **kwargs,
        )
        for fold_idx in range(n_splits)
    ]


def build_multi_asset_fold(
    asset_matrices: Sequence[np.ndarray],
    seq_len: int = 20,
    layout: str = "bar_major",
) -> tuple[np.ndarray, np.ndarray]:
    """Builds a 4D ``(n_windows, n_assets, ...)`` tensor via QuantWave."""
    if not asset_matrices:
        raise ValueError("asset_matrices must not be empty")
    n_features = int(asset_matrices[0].shape[1])
    flat_rows = [np.asarray(m, dtype=np.float64).ravel().tolist() for m in asset_matrices]
    data, shape, mask = build_multi_asset_tensor(
        flat_rows, seq_len=seq_len, num_features=n_features, layout=layout
    )
    arr = np.asarray(data, dtype=np.float32).reshape(shape)
    keep = np.asarray(mask, dtype=bool)
    return arr, keep


def build_volume_bar_records(
    closes: Sequence[float],
    volumes: Sequence[float],
    bucket_size: float,
) -> list[dict[str, float]]:
    """Aggregates raw close/volume ticks into QuantWave information-driven volume bars."""
    return build_volume_bars(list(closes), list(volumes), float(bucket_size))


def add_cyclical_encodings(
    minute_of_day: Sequence[float] | None = None,
    day_of_week: Sequence[float] | None = None,
    phase_radians: Sequence[float] | None = None,
) -> np.ndarray:
    """Computes QuantWave cyclical session and/or Hilbert phase encodings as ``float32``."""
    cols: list[np.ndarray] = []
    if minute_of_day is not None and day_of_week is not None:
        rows = [
            cyclical_session_encoding(float(m), float(d))
            for m, d in zip(minute_of_day, day_of_week, strict=True)
        ]
        cols.append(np.asarray(rows, dtype=np.float32))
    if phase_radians is not None:
        rows_p = [phase_encoding(float(p)) for p in phase_radians]
        cols.append(np.asarray(rows_p, dtype=np.float32))
    if not cols:
        raise ValueError("Provide (minute_of_day, day_of_week) and/or phase_radians")
    return np.concatenate(cols, axis=-1)


class QuantWaveTorchDataset:
    """PyTorch ``Dataset`` wrapping windowed ``(x, y, sample_weight)`` arrays."""

    def __new__(
        cls,
        x: np.ndarray,
        y: np.ndarray,
        sample_weights_arr: np.ndarray | None = None,
    ) -> Any:
        try:
            import torch
            from torch.utils.data import Dataset
        except ImportError as exc:
            raise ImportError(
                "PyTorch is required for QuantWaveTorchDataset. "
                "Install with `pip install 'quantwave-nn[torch]'`."
            ) from exc

        base_ds: Any = Dataset

        class _Ds(base_ds):
            def __init__(self) -> None:
                self.x = torch.as_tensor(x, dtype=torch.float32)
                self.y = torch.as_tensor(y, dtype=torch.float32)
                if sample_weights_arr is not None and len(sample_weights_arr) == len(y):
                    self.w = torch.as_tensor(sample_weights_arr, dtype=torch.float32)
                else:
                    self.w = torch.ones(len(y), dtype=torch.float32)

            def __len__(self) -> int:
                return int(self.x.shape[0])

            def __getitem__(self, idx: int) -> tuple[Any, Any, Any]:
                return self.x[idx], self.y[idx], self.w[idx]

        return _Ds()


def make_dataloaders(
    fold: WindowedFoldData,
    batch_size: int = 32,
    shuffle_train: bool = False,
) -> tuple[Any, Any]:
    """Creates ``(train_loader, test_loader)`` for a ``WindowedFoldData`` instance."""
    try:
        from torch.utils.data import DataLoader
    except ImportError as exc:
        raise ImportError(
            "PyTorch is required for make_dataloaders. "
            "Install with `pip install 'quantwave-nn[torch]'`."
        ) from exc

    train_ds = QuantWaveTorchDataset(fold.x_train, fold.y_train, fold.w_train)
    test_ds = QuantWaveTorchDataset(fold.x_test, fold.y_test, fold.w_test)
    train_loader: Any = DataLoader(train_ds, batch_size=batch_size, shuffle=shuffle_train)
    test_loader: Any = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
    return train_loader, test_loader


class DriftTriggeredRetrainer:
    """Monitors live prediction residuals via ``DriftMonitor`` and signals retrain events."""

    def __init__(
        self,
        baseline_residuals: Sequence[float],
        window_size: int = 50,
        warn_z: float = 2.5,
        drift_z: float = 4.0,
        pelt_penalty: float = 5.0,
        pelt_min_dist: int = 4,
    ) -> None:
        self.monitor = DriftMonitor.from_baseline(
            list(baseline_residuals),
            window_size=window_size,
            warn_z=warn_z,
            drift_z=drift_z,
            pelt_penalty=pelt_penalty,
            pelt_min_dist=pelt_min_dist,
        )
        self.events: list[dict[str, Any]] = []

    def step(self, residual: float) -> dict[str, Any]:
        """Updates the monitor with one residual and records non-nominal drift events."""
        event = self.monitor.update(float(residual))
        if event.get("status") != "ok":
            self.events.append(event)
        return event

    def should_retrain(self, residual: float) -> bool:
        return self.step(residual).get("status") == "drift"

    def reset(self) -> None:
        self.monitor.reset()
        self.events.clear()
