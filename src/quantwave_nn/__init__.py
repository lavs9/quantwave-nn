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
    "CausalMHAttentionNet",
    "Conv1dNet",
    "LearnableEmaLayer",
    "LearnableRsiLayer",
    "LstmNet",
    "MlpNet",
    "RegimeGatedEnsemble",
    "WindowedFoldData",
    "build_fold_data",
    "load_kan_from_json",
    "save_kan_to_json",
]
