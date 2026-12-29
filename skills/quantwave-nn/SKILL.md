---
name: quantwave-nn
description: Leakage-free financial deep learning with quantwave-nn (PyTorch TIN/KAN/Fuzzy layers, causal Conv1D/LSTM/Attention/TinStemNet/RegimeGatedEnsemble, purged CV, RevIN, DriftTriggeredRetrainer, PSR/DSR/PBO benchmarks). Trigger when importing quantwave_nn, wrapping Differentiable* indicators in PyTorch, building causal financial datasets, exporting KanNetwork JSON for Rust/WASM, or running PSR/DSR/PBO model benchmarks.
---

# quantwave-nn

PyTorch models, learnable **TIN / KAN / Fuzzy** autograd bridges (with exact analytical Rust derivatives), and leakage-free CV benchmarks built on `quantwave>=0.14.0`.

References:
- Full recipes, scaler guide & leakage checklist → [../../docs/recipes.md](../../docs/recipes.md)
- Architecture comparison & selection guide → [../../docs/architectures.md](../../docs/architectures.md)
- Detailed silent leakage & dtype traps → [PITFALLS.md](PITFALLS.md)
- Standalone runnable scripts → [../../examples/README.md](../../examples/README.md)
- Upstream `quantwave` core/ML primitives → [quantwave](https://github.com/lavs9/quantwave)

## Workflow

1. **Create labels before splitting, and keep them out of `feature_cols`.**
   Call `prepare_labels(df, pt=..., sl=..., max_holding=...)` for `triple_barrier` / `meta_labels` + `sample_weights`. Pass `t1` end indices when horizons overlap.
   *Done when:* target and forward-return columns never appear in `feature_cols`.
2. **Build folds strictly causally with `build_fold_data()` / `build_all_folds()`.**
   Keep `strict_causal_prefix=True` so feature screening (`screen_features`) and stateful scalers (`ExpandingScaler`, `RollingZScore`, `RollingRobustMad`) fit only on the pre-test prefix and call `.freeze()` before transforming test.
   *Done when:* every fold reports `scaler_fit_end` strictly before `test_idx[0]` (for folds `k >= 1`).
3. **Match tensor `layout` to the backbone.**
   - `"bar_major"` `(B, T, F)`: `MlpNet`, `LstmNet`, `CausalMHAttentionNet`, `TinStemNet`.
   - `"channel_major"` `(B, F, T)`: `Conv1dNet` (strictly left-padded causal).
   *Done when:* `Conv1dNet` receives `(B, F, T)` and sequential models receive `(B, T, F)`.
4. **Use TIN/KAN/Fuzzy layers instead of hand-unrolling indicators.**
   Use `LearnableEmaLayer`, `LearnableRsiLayer`, `LearnableMacdLayer`, `LearnableAtrLayer`, `LearnableBollingerLayer`, `LearnableKalmanLayer`, `FuzzyEncodingLayer`, or `KanTorchAdapter` (+ `verify_kan_json_parity` before serving in Rust/WASM).
   *Done when:* gradients flow through exact analytical derivatives and exported KAN JSON matches at `atol=1e-12`.
5. **Evaluate with `PSR`, `DSR`, and `PBO` — never raw accuracy alone.**
   Run `python -m quantwave_nn.benchmark --data <ohlcv.parquet>` to score out-of-sample returns accounting for skew, kurtosis, multiple testing (`n_trials`), and overfitting probability.
   *Done when:* candidate selection cites `PSR`, `DSR`, and `PBO` alongside MSE/accuracy.
6. **Monitor live residuals with `DriftTriggeredRetrainer`.**
   Initialize from baseline out-of-sample residuals and trigger offline refits on `"drift"` status.
   *Done when:* production loops call `should_retrain(residual)` and `.reset()` after refit.

## Common Traps

- **Wrong `layout` for `Conv1dNet`:** Feeding `(B, T, F)` treats features as time steps silently if `F` and `T` are close. Always use `layout="channel_major"`.
- **Forgetting `denormalize_revin_predictions()`:** `scaler_kind="revin"` normalizes each window independently; invert predictions using `fold.test_revin_stats` before comparing to raw targets/prices.
- **Mixing `float64` span parameters blindly:** `Learnable*Layer` keeps learnable spans/noise in `float64` for analytical recurrence accuracy while preserving input tensor dtype on outputs.
- **Assuming `Learnable*Layer` takes 2D `(B, T)`:** Those layers expect 1D `(T,)` sequences; iterate per sample (as `TinStemNet` does) or use `TinStemNet` directly for batched inputs.
- **Using `padding="same"` in custom Conv1D models:** Leaks future bars — use `Conv1dNet` (left-only padding).
- **Selecting models with raw accuracy on noisy returns:** Always run `run_benchmark` / `benchmark.py` for `PSR`/`DSR`/`PBO`.
