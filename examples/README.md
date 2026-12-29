# Examples

Standalone Python examples covering every `quantwave-nn` workflow.

| Script | Requires PyTorch? | What it shows |
|---|---|---|
| [`01_leakage_free_pipeline.py`](01_leakage_free_pipeline.py) | Optional (uses `make_dataloaders` if installed) | `generate_multi_regime_ohlcv` → `prepare_labels` → `build_all_folds` → `DataLoader` |
| [`02_tin_autograd_training.py`](02_tin_autograd_training.py) | Yes | Training `LearnableEmaLayer`, `LearnableRsiLayer`, `LearnableKalmanLayer`, and `FuzzyEncodingLayer` with exact analytical gradients |
| [`03_kan_export_rust_parity.py`](03_kan_export_rust_parity.py) | No (`KanTorchAdapter.fit` works directly on arrays) | Train `KanTorchAdapter`, save JSON, and assert `verify_kan_json_parity(..., atol=1e-12)` |
| [`04_causal_backbones_and_moe.py`](04_causal_backbones_and_moe.py) | Yes | `Conv1dNet` causality perturbation test, `CausalMHAttentionNet` + `add_cyclical_encodings`, `TinStemNet`, `RegimeGatedEnsemble` |
| [`05_revin_and_drift_loop.py`](05_revin_and_drift_loop.py) | No | `scaler_kind="revin"` + `denormalize_revin_predictions` + `DriftTriggeredRetrainer` |
| [`06_volume_bars_and_multi_asset.py`](06_volume_bars_and_multi_asset.py) | No | `build_volume_bar_records` and 4D `build_multi_asset_fold` |
| [`07_end_to_end_benchmark_custom.py`](07_end_to_end_benchmark_custom.py) | Yes | Programmatic `run_benchmark()` on synthetic or custom CSV/Parquet OHLCV with `PSR`/`DSR`/`PBO` |

Run any script after `pip install -e ".[torch]"`:

```bash
python examples/01_leakage_free_pipeline.py
```
