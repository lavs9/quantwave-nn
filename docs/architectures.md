# Architectures Guide

Comparison of the six causal reference models in `quantwave_nn.models` and when to pick each.

## Summary Matrix

| Model | Layout | Input shape | Causality guarantee | Inductive bias | Best starting use case |
|---|---|---|---|---|---|
| `MlpNet` | `"bar_major"` | `(B, T, F)` | Causal window only (flattens full history) | None (dense over all lags) | Fast tabular-style baseline |
| `Conv1dNet` | `"channel_major"` | `(B, F, T)` | **Left-only padding** + dilated residual blocks (`dilation = 2^l`) | Local multi-scale motif/pattern detector | Short-to-medium lag filters, fast GPU/CPU throughput |
| `LstmNet` | `"bar_major"` | `(B, T, F)` | Unidirectional recurrence (never bidirectional) | Persistent latent state across regime swings | Trend/momentum persistence, modest sample counts |
| `CausalMHAttentionNet` | `"bar_major"` | `(B, T, F)` (+ optional `extra_pos`) | Upper-triangular boolean `mask` + optional `src_key_padding_mask` | Content-based lag weighting + sinusoidal/cyclical time encoding | Session-aware intraday data, variable-length padded sequences |
| `TinStemNet` | `"bar_major"` | `prices: (B, T)`, `extra_features: (B, T, F_extra)` | Causal `DifferentiableEma` + `DifferentiableRsi` (+ optional `FuzzyEncodingLayer`) feeding any backbone | Domain-grounded learnable indicator stem with exact analytical gradients | Small/noisy financial series where raw prices overfit |
| `RegimeGatedEnsemble` | Any | `probs: (B, K)`, `experts: (B, K, ...)` | Uses externally supplied causal regime posteriors (e.g. HMM) | Mixture-of-Experts specialization by market regime | Combining trend/chop/mean-reversion specialists |

## Key Design Decisions

### 1. Why Left-Padded `Conv1dNet`?
PyTorch's `padding="same"` pads both sides of the sequence, leaking bars `t + 1 .. t + k/2` into step `t`. `Conv1dNet` computes `left_pad = (kernel_size - 1) * dilation` and calls `functional.pad(x, (self.left_pad, 0))` so `forward_sequence(x)[:, :, :t]` is invariant to any perturbation at indices `>= t` (demonstrated in [`examples/04_causal_backbones_and_moe.py`](../examples/04_causal_backbones_and_moe.py)).

### 2. Why `TinStemNet` Normalizes EMA Relative to Price
Raw price levels drift across years and instruments. `TinStemNet` computes `(p - ema(p)) / |p|` and `rsi(p) / 100.0` (optionally expanded through `FuzzyEncodingLayer("rsi")`), keeping stem activations bounded and dimensionless before entering the chosen backbone (`"lstm"`, `"conv1d"`, `"attention"`, or `"mlp"`).

### 3. Why `RegimeGatedEnsemble` Normalizes Safely
If a row of regime probabilities sums to `0` (e.g. degenerate posterior during warmup), `forward_batch` falls back to uniform `1 / K` weights instead of emitting `NaN`.

### 4. Practical Selection Path
1. Run `python -m quantwave_nn.benchmark` to establish `MlpNet` and `LstmNet` baselines under purged CV.
2. Compare `Conv1dNet` (motif speed) and `TinStemNet` (learnable indicator inductive bias) using **`PSR`**, **`DSR`**, and **`PBO`** — not MSE alone.
3. Combine the strongest complementary models with `RegimeGatedEnsemble` driven by calibrated `quantwave` HMM regime probabilities.
