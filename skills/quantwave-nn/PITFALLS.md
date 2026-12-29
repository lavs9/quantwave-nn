# `quantwave-nn` Pitfalls

Detailed silent leakage and shape/dtype traps beyond [SKILL.md](SKILL.md).

## 1. Feeding `bar_major` `(B, T, F)` into `Conv1dNet`
`Conv1dNet` expects `channel_major` `(B, F, T)`. If `T` and `F` are similar or accidentally match, PyTorch will run without raising — silently convolving across features instead of time!
- **Fix:** pass `layout="channel_major"` to `build_fold_data()` for `Conv1dNet` (or `.transpose(1, 2).contiguous()`).

## 2. Fitting Scalers or Screening Features on Full Train (Folds `k >= 1`)
In purged K-fold where test lies in the middle of the timeline (`train = before + after`), fitting `ExpandingScaler` or `screen_features` on all of `train_idx` leaks post-test statistics back into eval.
- **Fix:** keep `strict_causal_prefix=True` (default in `build_fold_data`).

## 3. Forgetting `t1` on Multi-Bar Labels
`triple_barrier(max_holding=H)` creates labels whose outcome depends on up to `H` future bars. Without passing `t1` to `build_fold_data(..., t1=t1)`, rows right before the test fold leak into the test period.

## 4. Putting Target or Forward-Return Columns inside `feature_cols`
Never pass `label`, `meta_label`, or `fwd_ret_1` inside `feature_cols`.

## 5. Treating `RevIn` Outputs as Raw Prices/Returns
When `scaler_kind="revin"`, each window is normalized independently with its own `(mean, std)`.
- **Fix:** invert with `denormalize_revin_predictions(preds, fold.test_revin_stats, feature_idx=0)` before comparing to unnormalized targets or computing PnL.

## 6. Passing 2D `(B, T)` Tensors to `Learnable*Layer`
`LearnableEmaLayer`, `LearnableRsiLayer`, `LearnableMacdLayer`, `LearnableAtrLayer`, `LearnableBollingerLayer`, and `LearnableKalmanLayer` operate on 1D sequences `(T,)`.
- **Fix:** iterate per sample inside `forward` or use `TinStemNet` for batched training.

## 7. Picking Models by Accuracy or MSE Alone
High directional accuracy on tiny returns can still lose money after skew/tail losses or multiple-testing bias. Always inspect **`PSR`**, **`DSR`**, and **`PBO`** from `run_benchmark()`.
