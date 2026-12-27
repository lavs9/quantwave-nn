# quantwave-nn

[![PyPI version](https://img.shields.io/pypi/v/quantwave-nn?color=blue)](https://pypi.org/project/quantwave-nn/)
[![Python versions](https://img.shields.io/pypi/pyversions/quantwave-nn)](https://pypi.org/project/quantwave-nn/)
[![CI](https://github.com/lavs9/quantwave-nn/actions/workflows/ci.yml/badge.svg)](https://github.com/lavs9/quantwave-nn/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/lavs9/quantwave-nn/blob/main/LICENSE)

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
pip install "quantwave-nn[torch]"
```

Or without PyTorch (if you only need the `quantwave`-backed dataset / labeling / drift helpers):

```bash
pip install quantwave-nn
```

Requires `quantwave>=0.14.0` (installed automatically from PyPI). For CPU-only PyTorch development:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
```

## Quick Start

```python
from quantwave_nn import TinStemNet, build_fold_data, prepare_labels
from quantwave_nn.benchmark import generate_multi_regime_ohlcv

df = generate_multi_regime_ohlcv(n=1200)
labeled, target_col, weights = prepare_labels(df, pt=0.015, sl=0.015, max_holding=10)
fold = build_fold_data(
    labeled,
    feature_cols=["ret_1", "vol_20", "mom_5", "mom_20"],
    target_col=target_col,
    seq_len=16,
    scaler_kind="rolling_zscore",
)
model = TinStemNet(seq_len=16, num_extra_features=len(fold.selected_features) - 1)
```

CLI benchmark and test suite:

```bash
pytest -v
python -m quantwave_nn.benchmark --rows 1200 --epochs 8
python -m quantwave_nn.benchmark --data path/to/nifty_ohlcv.parquet
```
