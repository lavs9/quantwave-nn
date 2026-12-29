# Recipes & Integration Guide

End-to-end patterns for building leakage-free financial neural networks with `quantwave-nn` and `quantwave`.

## 1. Choosing a Causal Scaler (`scaler_kind`)

| `scaler_kind` | Underlying Rust class | Best for | Test-time behavior |
|---|---|---|---|
| `"expanding"` | `ExpandingScaler` | Stationary features (returns, z-scores, ratios) | Fits strictly on pre-test prefix, calls `.freeze()`, transforms test |
| `"rolling_zscore"` | `RollingZScore` | Slowly drifting volatility / momentum features | Fits strictly on pre-test prefix, calls `.freeze()`, transforms test |
| `"rolling_mad"` | `RollingRobustMad` | Fat-tailed series with outlier spikes (earnings, circuit gaps) | Median/MAD scaling frozen before test |
| `"revin"` | `RevIn` | Non-stationary price levels or level-forecasting heads | Normalizes each window independently; saves `train_revin_stats` / `test_revin_stats` for `denormalize_revin_predictions()` |

Always keep `strict_causal_prefix=True` (the default) so folds `k >= 1` never leak post-test training statistics back into scaler fitting or `screen_features()`.

## 2. Exact Analytical Gradients with TIN Layers

Unlike finite-difference or naive PyTorch unrolling of indicators, every `Learnable*Layer` calls `quantwave.ml.Differentiable*` inside a custom `torch.autograd.Function`, returning **exact analytical derivatives** with respect to indicator spans / Kalman noise:

| Layer | Inputs | Outputs | Learnable parameters (`float64`) |
|---|---|---|---|
| `LearnableEmaLayer` | `prices: (T,)` | `ema: (T,)` | `span` |
| `LearnableRsiLayer` | `prices: (T,)` | `rsi: (T,)` | `span` |
| `LearnableMacdLayer` | `prices: (T,)` | `(macd, signal)` | `fast_span`, `slow_span`, `signal_span` |
| `LearnableAtrLayer` | `(highs, lows, closes)` | `atr: (T,)` | `span` |
| `LearnableBollingerLayer` | `prices: (T,)` | `(mid, upper, lower, percent_b)` | `span` |
| `LearnableKalmanLayer` | `observations: (T,)` | `estimate: (T,)` | `q`, `r` |
| `FuzzyEncodingLayer` | `x: (...)` | `(..., n_terms)` | Exact input gradients `d(mu_k)/dx` |

### Tips
- Parameters are stored as **`torch.float64`** inside the layer to match Rust's `f64` recurrence precision; inputs can remain `float32` (outputs preserve input dtype).
- Always inspect learned spans (`layer.span.item()`) after training — if a span hits `min_span` or `max_span`, add light regularization or adjust the learning rate.
- `Learnable*Layer` operates on **1D sequences `(T,)`** (for batched inputs, iterate per sample as `TinStemNet` does).
- See [`examples/02_tin_autograd_training.py`](../examples/02_tin_autograd_training.py).

## 3. Train KAN in Python → Serve in Pure Rust or WASM

`KanTorchAdapter` wraps QuantWave's native B-spline `KanNetwork`. Train in Python, serialize to JSON, verify bit-exact parity (`atol=1e-12`), and load the same JSON directly inside Rust/WASM with zero PyTorch dependency at inference time:

```python
from quantwave_nn import KanTorchAdapter, verify_kan_json_parity

adapter = KanTorchAdapter.from_config(layers=[2, 6, 1], grid_size=5, spline_order=3, seed=0)
adapter.fit(x_train, y_train, epochs=200, learning_rate=0.01, val_split=0.2)
assert verify_kan_json_parity(adapter.network, x_sample, "kan_model.json", atol=1e-12)
```

See [`examples/03_kan_export_rust_parity.py`](../examples/03_kan_export_rust_parity.py).

## 4. Strict Causality in Backbones

- **`Conv1dNet`** uses **left-only padding** (`functional.pad(x, (left_pad, 0))`) and takes **`channel_major` `(B, F, T)`** tensors. Standard PyTorch `padding="same"` leaks future bars!
- **`CausalMHAttentionNet`** builds an upper-triangular boolean mask (`torch.triu(..., diagonal=1)`) plus sinusoidal positional encoding from `quantwave.ml.sinusoidal_position_encoding`, with optional `extra_pos` from `add_cyclical_encodings()` (session minute, day of week, Hilbert phase).
- **`RegimeGatedEnsemble`** normalizes regime weights safely (falling back to uniform when row sum ≈ 0) for both scalar online routing (`predict`) and batched training (`forward_batch`).

## 5. Production Drift Loop (`DriftTriggeredRetrainer`)

Monitor live prediction residuals with QuantWave's PELT + z-score `DriftMonitor`:

```python
from quantwave_nn import DriftTriggeredRetrainer

retrainer = DriftTriggeredRetrainer(baseline_residuals, window_size=50, warn_z=2.5, drift_z=4.0)
for residual in live_residuals:
    if retrainer.should_retrain(residual):
        # Trigger offline refit using build_fold_data() + reset()
        retrainer.reset()
```

See [`examples/05_revin_and_drift_loop.py`](../examples/05_revin_and_drift_loop.py).

## 6. Running Institutional Benchmarks on Real Data

```bash
# Built-in 3-regime synthetic OHLCV (bull trend, high-vol chop, mean-reverting bear)
python -m quantwave_nn.benchmark --rows 1500 --epochs 10

# Your own NIFTY / EURUSD / equities CSV or Parquet (needs a `close` column)
python -m quantwave_nn.benchmark --data nifty_5m.parquet --epochs 12
```

How to read the output:
- Never select a model by raw `Acc` or `OOS MSE` alone.
- Prefer models with strong **`PSR`** (confidence that Sharpe > 0 accounting for skew/kurtosis), **`DSR`** (deflated for `n_trials` and cross-model variance), and low **`PBO`** (probability the best in-sample model underperforms out-of-sample).

## 7. Common Leakage & Silent Bugs Checklist

1. **Passing `bar_major` `(B, T, F)` into `Conv1dNet`:** Must be `channel_major` `(B, F, T)` (or transpose `x.transpose(1, 2).contiguous()`).
2. **Keeping `label` / `meta_label` / `fwd_ret_1` inside `feature_cols`:** Always pass label columns exclusively via `target_col`.
3. **Forgetting `t1` when labels span multiple bars:** For `triple_barrier(max_holding=H)`, pass `t1` (label end indices) to `build_fold_data(..., t1=t1)` so overlapping train windows are purged cleanly.
4. **Comparing raw `RevIn` predictions to unnormalized targets:** Invert with `denormalize_revin_predictions(preds, fold.test_revin_stats, feature_idx=0)`.
5. **Shuffling time-series validation or calling `scaler.batch()` on full data:** Keep `shuffle_train=False` for sequential debugging and always let `build_fold_data` fit and freeze scalers causally.
