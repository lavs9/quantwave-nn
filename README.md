# quantwave-nn

[![PyPI version](https://img.shields.io/pypi/v/quantwave-nn?color=blue)](https://pypi.org/project/quantwave-nn/)
[![Python versions](https://img.shields.io/pypi/pyversions/quantwave-nn)](https://pypi.org/project/quantwave-nn/)
[![CI](https://github.com/lavs9/quantwave-nn/actions/workflows/ci.yml/badge.svg)](https://github.com/lavs9/quantwave-nn/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/lavs9/quantwave-nn/blob/main/LICENSE)

PyTorch neural-network models, learnable **TIN / KAN / Fuzzy** autograd bridges (with exact analytical gradients), and leakage-free financial benchmarks built on top of [`quantwave`](https://github.com/lavs9/quantwave).

```mermaid
flowchart LR
    DF["OHLCV DataFrame\n(Polars)"] --> LAB["prepare_labels()\ntriple_barrier + sample_weights"]
    LAB --> SPLIT["purged_kfold()\n+ embargo"]
    SPLIT --> SCR["screen_features()\n(train prefix only)"]
    SCR --> SC["Causal Scaler\nExpanding / Rolling / RevIn\n(freeze before test)"]
    SC --> WIN["WindowedTensorBuilder\nbar_major / channel_major"]
    WIN --> NN["Causal Models / TIN Stem\nMLP / Conv1D / LSTM / Attn / MoE"]
    NN --> EVAL["QuantWave Validation\nPSR / DSR / PBO + DriftMonitor"]
```

## QuantWave Ecosystem

| Repo / Package | Role |
|---|---|
| [`quantwave`](https://github.com/lavs9/quantwave) (Rust + Python) | Pure Rust core (`Next<T>`), Polars `.ta`/`.bt`, backtester, Options India, framework-agnostic `quantwave.ml` |
| **`quantwave-nn`** (this repo) | PyTorch autograd bridges (`TIN`/`KAN`/`Fuzzy`), causal architectures, leakage-free CV datasets, and `PSR`/`DSR`/`PBO` benchmarks |
| [`quantwave-charts`](https://github.com/lavs9/quantwave-charts) (TS + WASM) | Browser charting adapters (Lightweight Charts, uPlot, ECharts) powered by [`@quantwave/wasm`](https://www.npmjs.com/package/@quantwave/wasm) |

## API Matrix

| Module | Components |
|---|---|
| `quantwave_nn.tin_layers` | `LearnableEmaLayer`, `LearnableRsiLayer`, `LearnableMacdLayer`, `LearnableAtrLayer`, `LearnableBollingerLayer`, `LearnableKalmanLayer`, `FuzzyEncodingLayer`, `KanTorchAdapter`, `save_kan_to_json`, `load_kan_from_json`, `verify_kan_json_parity` |
| `quantwave_nn.datasets` | `prepare_labels`, `build_fold_data`, `build_all_folds`, `WindowedFoldData`, `denormalize_revin_predictions`, `build_multi_asset_fold`, `build_volume_bar_records`, `add_cyclical_encodings`, `QuantWaveTorchDataset`, `make_dataloaders`, `DriftTriggeredRetrainer` |
| `quantwave_nn.models` | `MlpNet`, `Conv1dNet` (strictly left-padded causal), `LstmNet`, `CausalMHAttentionNet`, `TinStemNet`, `RegimeGatedEnsemble` |
| `quantwave_nn.benchmark` | `generate_multi_regime_ohlcv`, `load_ohlcv`, `run_benchmark`, `ModelBenchmarkResult`, CLI (`python -m quantwave_nn.benchmark`) |

## Tensor Layout Compatibility

| Model | Required `layout` | Input shape |
|---|---|---|
| `MlpNet` | `"bar_major"` | `(B, T, F)` |
| `LstmNet` | `"bar_major"` | `(B, T, F)` |
| `CausalMHAttentionNet` | `"bar_major"` | `(B, T, F)` (+ optional `extra_pos`) |
| `TinStemNet` | `"bar_major"` | `prices: (B, T)`, optional `extra_features: (B, T, F_extra)` |
| `Conv1dNet` | `"channel_major"` | `(B, F, T)` |

## Install

```bash
pip install "quantwave-nn[torch]"
```

Without PyTorch (dataset, labeling, volume-bar, and drift helpers only):

```bash
pip install quantwave-nn
```

Requires `quantwave>=0.14.0`. For CPU-only PyTorch development:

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

## Guides, Examples & Agent Skill

- **[Recipes & Leakage Checklist](docs/recipes.md)** — scaler selection, TIN analytical gradients, KAN JSON round-trip to Rust/WASM, MoE gating, drift retraining, and common traps.
- **[Architectures Guide](docs/architectures.md)** — comparison of `MlpNet`, `Conv1dNet`, `LstmNet`, `CausalMHAttentionNet`, `TinStemNet`, and `RegimeGatedEnsemble`.
- **[Examples (`examples/`)](examples/README.md)** — 7 standalone Python scripts covering every surface (`01_leakage_free_pipeline.py` through `07_end_to_end_benchmark_custom.py`).
- **[Agent Skill (`skills/quantwave-nn/`)](skills/quantwave-nn/SKILL.md)** — installable skill (+ [PITFALLS.md](skills/quantwave-nn/PITFALLS.md)) teaching coding agents `quantwave-nn` workflows, layout rules, and leakage traps.

## Benchmarks & Tests

```bash
pytest -v
python -m quantwave_nn.benchmark --rows 1200 --epochs 8
python -m quantwave_nn.benchmark --data path/to/nifty_ohlcv.parquet --epochs 12
```

The benchmark CLI reports out-of-sample directional accuracy, MSE, observed Sharpe, **`PSR`** (Probabilistic Sharpe Ratio), **`DSR`** (Deflated Sharpe Ratio across all evaluated models), and **`PBO`** (Probability of Backtest Overfitting) on either the built-in 3-regime synthetic generator or your own CSV/Parquet OHLCV dataset. Run it locally against your target instrument rather than relying on synthetic headline numbers.

## License

MIT
