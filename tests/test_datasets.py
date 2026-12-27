"""Leakage, normalization, multi-asset, volume-bar, and DriftMonitor tests."""

import numpy as np
import polars as pl
import pytest

from quantwave_nn import (
    DriftTriggeredRetrainer,
    add_cyclical_encodings,
    build_all_folds,
    build_fold_data,
    build_multi_asset_fold,
    build_volume_bar_records,
    denormalize_revin_predictions,
    make_dataloaders,
    prepare_labels,
)


def _sample_df(n: int = 300, seed: int = 11) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    rets = rng.normal(loc=0.0005, scale=0.01, size=n)
    close = 100.0 * np.exp(np.cumsum(rets))
    sig = rng.normal(size=n)
    return pl.DataFrame(
        {
            "close": close,
            "f1": sig,
            "f2": sig + rng.normal(scale=0.01, size=n),
            "f3": rng.normal(size=n),
            "y": np.roll(sig, -1),
        }
    )


def test_build_fold_data_strict_causal_prefix_blocks_future_leak():
    df_a = _sample_df()
    # Perturb rows strictly after fold 2's test window — must not change scaler stats!
    f1 = df_a["f1"].to_numpy().copy()
    f1[-40:] += 1000.0
    df_b = df_a.with_columns(pl.Series("f1", f1))

    fold_a = build_fold_data(
        df_a, ["f1", "f2", "f3"], "y", seq_len=10, n_splits=5, fold=2, strict_causal_prefix=True
    )
    fold_b = build_fold_data(
        df_b, ["f1", "f2", "f3"], "y", seq_len=10, n_splits=5, fold=2, strict_causal_prefix=True
    )
    assert fold_a.scaler_fit_end is not None
    assert fold_a.scaler_fit_end < 120
    assert fold_a.selected_features == fold_b.selected_features
    np.testing.assert_allclose(fold_a.x_test, fold_b.x_test, rtol=0.0, atol=1e-6)
    assert all(s.mode == "eval" for s in fold_a.scalers)


def test_all_scalers_and_revin_round_trip():
    df = _sample_df(200)
    for kind in ("expanding", "rolling_zscore", "rolling_mad", "revin"):
        fold = build_fold_data(
            df,
            ["f1", "f3"],
            "y",
            seq_len=8,
            n_splits=4,
            fold=2,
            scaler_kind=kind,
            rolling_period=20,
        )
        assert np.isfinite(fold.x_train).all()
        assert np.isfinite(fold.x_test).all()
        if kind == "revin":
            assert fold.test_revin_stats is not None
            restored = denormalize_revin_predictions(
                np.zeros(len(fold.x_test)), fold.test_revin_stats, feature_idx=0
            )
            assert restored.shape == (len(fold.x_test),)
            assert np.isfinite(restored).all()


def test_build_all_folds_dataloaders_and_labels():
    pytest.importorskip("torch")
    df = _sample_df(240)
    labeled, target_col, weights = prepare_labels(df, pt=0.015, sl=0.015, max_holding=8)
    labeled = labeled.with_columns(pl.Series("sw", weights))
    folds = build_all_folds(
        labeled,
        ["f1", "f3"],
        target_col,
        seq_len=8,
        n_splits=4,
        sample_weight_col="sw",
    )
    assert len(folds) == 4
    tr_loader, te_loader = make_dataloaders(folds[1], batch_size=16)
    xb, yb, wb = next(iter(tr_loader))
    assert xb.ndim == 3 and yb.ndim == 1 and wb.ndim == 1
    assert len(list(te_loader)) >= 1


def test_multi_asset_volume_bars_cyclical_and_drift():
    rng = np.random.default_rng(7)
    a1 = rng.normal(size=(40, 3))
    a2 = rng.normal(size=(40, 3))
    tensor, mask = build_multi_asset_fold([a1, a2], seq_len=10, layout="bar_major")
    assert tensor.shape == (31, 2, 10, 3)
    assert mask.shape == (31,)
    assert mask.all()

    bars = build_volume_bar_records([100.0 + i for i in range(20)], [15.0] * 20, bucket_size=50.0)
    assert len(bars) >= 4

    cyc = add_cyclical_encodings(
        minute_of_day=[60.0, 120.0], day_of_week=[1.0, 2.0], phase_radians=[0.0, np.pi / 2]
    )
    assert cyc.shape == (2, 6)

    retrainer = DriftTriggeredRetrainer(
        baseline_residuals=rng.normal(0.0, 0.1, size=80).tolist(),
        window_size=20,
        warn_z=2.0,
        drift_z=3.0,
    )
    triggered = any(retrainer.should_retrain(5.0) for _ in range(30))
    assert triggered
    assert len(retrainer.events) > 0
