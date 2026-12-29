"""RevIN per-window normalization (with exact denormalization) + live DriftTriggeredRetrainer."""

from __future__ import annotations

import numpy as np

from quantwave_nn import (
    DriftTriggeredRetrainer,
    build_fold_data,
    denormalize_revin_predictions,
    prepare_labels,
)
from quantwave_nn.benchmark import generate_multi_regime_ohlcv


def main() -> None:
    df = generate_multi_regime_ohlcv(n=900, seed=7)
    labeled, target_col, _weights = prepare_labels(df, pt=0.015, sl=0.015, max_holding=10)

    fold = build_fold_data(
        labeled,
        feature_cols=["close", "ret_1", "vol_20"],
        target_col=target_col,
        seq_len=16,
        n_splits=4,
        fold=1,
        scaler_kind="revin",
    )
    assert fold.test_revin_stats is not None

    # Pretend a model outputs the last normalized close value in each window.
    norm_preds = fold.x_test[:, -1, 0]
    restored = denormalize_revin_predictions(norm_preds, fold.test_revin_stats, feature_idx=0)
    print(
        f"RevIN test windows={len(restored)} "
        f"norm_mean={float(norm_preds.mean()):.4f} restored_mean={float(restored.mean()):.2f}"
    )

    # Monitor live residuals for regime shifts / model degradation.
    rng = np.random.default_rng(0)
    baseline = rng.normal(0.0, 0.01, size=120).tolist()
    retrainer = DriftTriggeredRetrainer(baseline, window_size=30, warn_z=2.5, drift_z=4.0)

    shifted_stream = np.concatenate(
        [rng.normal(0.0, 0.01, size=40), rng.normal(0.08, 0.01, size=40)]
    )
    triggered_at = None
    for i, residual in enumerate(shifted_stream):
        if retrainer.should_retrain(float(residual)):
            triggered_at = i
            break
    print(f"DriftTriggeredRetrainer triggered_at={triggered_at} events={len(retrainer.events)}")


if __name__ == "__main__":
    main()
