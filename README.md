# quantwave-nn

PyTorch neural-network models, learnable **TIN / KAN** bridges, and leakage-free financial benchmarks built on top of [`quantwave`](https://github.com/lavs9/quantwave).

## Why a Separate Repo?

`quantwave` stays lean, pure Rust (`unsafe_code = "forbid"`, `panic = "deny"`), Polars-native, and WASM-small — owning **framework-agnostic, zero-PyTorch** causal primitives (`Next<T>` streaming == batch parity).

`quantwave-nn` owns **framework-specific deep learning**:
- `torch.nn.Module` / `torch.autograd.Function` bridges around QuantWave's differentiable `TIN` indicators (`DifferentiableEma`, `DifferentiableRsi`, …) and `KanNetwork` JSON export.
- Leakage-free `DataLoader` pipelines built from `quantwave.ml.WindowedTensorBuilder`, causal normalizers (`RollingZScore`, `RollingRobustMad`, `ExpandingScaler`, `RevIn`), `quantwave.feature_screener`, `quantwave.feature_labels`, and `quantwave.feature_splits.purged_kfold`.
- Reference backbones with **proper causal masking and positional encodings**: `MLP`, `Conv1DNet` (`channel_major`), `LSTMNet`, `MHAttentionNet` (causal + sinusoidal/cyclical encodings), and `RegimeGatedEnsemble`.
- Reproducible benchmarks inspired by *Neural Networks for Algorithmic Trading with MQL5* — without its overlapping-window leakage, global normalizer leakage, or un-frozen live `BatchNorm` drift.

## Install

> **Note:** Until `quantwave>=0.14.0` is published on PyPI with the `quantwave-32no.1–.6` ML building blocks (`WindowedTensorBuilder`, `RollingZScore`, `FuzzyEncoder`, `DriftMonitor`, `feature_screener`), install `quantwave` from your local checkout:

```bash
pip install -e ../quantwave
pip install -e ".[dev]"
```

## Quick Start

```bash
pytest -v
python -m quantwave_nn.benchmark
```

## Architecture

- `src/quantwave_nn/datasets.py` — causal windowing + fold-safe normalization + `purged_kfold` `DataLoader` builder.
- `src/quantwave_nn/tin_layers.py` — PyTorch `nn.Module` wrappers over `quantwave.ml.Differentiable*` + `KanNetwork` JSON round-trip helpers.
- `src/quantwave_nn/models.py` — `MlpNet`, `Conv1dNet`, `LstmNet`, `CausalMHAttentionNet`, `RegimeGatedEnsemble`.
- `src/quantwave_nn/benchmark.py` — end-to-end leak-free comparison script (`MLP` vs `Conv1D` vs `LSTM` vs `CausalMHAttention`).
