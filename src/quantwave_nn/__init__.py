"""quantwave-nn: PyTorch models, TIN/KAN bridges, and leakage-free benchmarks on QuantWave."""

from .datasets import WindowedFoldData, build_fold_data
from .models import (
    CausalMHAttentionNet,
    Conv1dNet,
    LstmNet,
    MlpNet,
    RegimeGatedEnsemble,
)
from .tin_layers import (
    LearnableEmaLayer,
    LearnableRsiLayer,
    load_kan_from_json,
    save_kan_to_json,
)

__all__ = [
    "WindowedFoldData",
    "build_fold_data",
    "MlpNet",
    "Conv1dNet",
    "LstmNet",
    "CausalMHAttentionNet",
    "RegimeGatedEnsemble",
    "LearnableEmaLayer",
    "LearnableRsiLayer",
    "load_kan_from_json",
    "save_kan_to_json",
]
