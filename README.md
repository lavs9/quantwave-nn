# quantwave-nn

PyTorch neural-network models, learnable **TIN / KAN / Fuzzy** autograd bridges, and leakage-free financial benchmarks built on top of [`quantwave`](https://github.com/lavs9/quantwave).

## Why a Separate Repo?

`quantwave` stays lean, pure Rust (`unsafe_code = "forbid"`, `panic = "deny"`), Polars-native, and WASM-small — owning **framework-agnostic, zero-PyTorch** causal primitives (`Next<T>` streaming == batch parity).

`quantwave-nn` owns **framework-specific deep learning**:
- **TIN / Fuzzy / KAN bridges (`tin_layers.py`)**: PyTorch `nn.Module` + `autograd.Function` wrappers for `DifferentiableEma`, `DifferentiableRsi`, `DifferentiableMacd`, `DifferentiableAtr`, `DifferentiableBollinger`, `DifferentiableKalman`, and `FuzzyEncoder`, plus `KanTorchAdapter` with JSON round-trip parity verification for pure-Rust/WASM serving.
- **Leakage-free datasets & drift loops (`datasets.py`)**: Purged K-fold `WindowedFoldData` + `build_all_folds` + `QuantWaveTorchDataset` / `make_dataloaders`, strict pre-test causal prefix scaling (`ExpandingScaler`, `RollingZScore`, `RollingRobustMad`, `RevIn` with exact denormalization), `triple_barrier` / `meta_labels` / `sample_weights`, `build_multi_asset_fold`, `build_volume_bar_records`, `add_cyclical_encodings`, and `DriftTriggeredRetrainer`.
- **Causal architectures (`models.py`)**: `MlpNet`, strictly **left-padded causal** `Conv1dNet`, multi-layer `LstmNet`, `CausalMHAttentionNet` (sinusoidal + optional cyclical positional encodings, causal mask, key-padding mask), `TinStemNet` (end-to-end learnable indicator stem), and batched `RegimeGatedEnsemble`.
- **Institutional benchmarks (`benchmark.py`)**: Multi-regime OHLCV (or custom `--data` CSV/Parquet for NIFTY/EURUSD) with `triple_barrier`, `sample_weights`, `purged_kfold`, early stopping, and QuantWave **`PSR` / `DSR` / `PBO`** validation metrics.

## Install

```bash
pip install -e ".[dev]"
```

Requires `quantwave>=0.14.0` (installed automatically from PyPI). For CPU-only PyTorch:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
```

## Quick Start

```bash
pytest -v
python -m quantwave_nn.benchmark --rows 1200 --epochs 8
python -m quantwave_nn.benchmark --data path/to/nifty_ohlcv.parquet
```
